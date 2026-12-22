//! fastsave: GIL-free image encoders for diffusion outputs.
//!
//! Every encode function releases the GIL (`py.detach`) so a Python thread pool
//! can overlap encoding with the next generation step.
use numpy::{PyArrayMethods, PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use std::io::Write;

// ---------------------------------------------------------------- helpers

fn shape_hw3(shape: &[usize]) -> PyResult<(usize, usize, usize)> {
    match shape {
        [h, w, c] if *c == 3 || *c == 4 => Ok((*h, *w, *c)),
        _ => Err(PyValueError::new_err("expected HxWx3 or HxWx4 array")),
    }
}

/// float [0,1] -> u8, same rounding as `(x*255).round()` after clipping.
#[inline]
fn f32_to_u8(src: &[f32], dst: &mut [u8]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
}

fn png_filter(name: &str) -> PyResult<png::Filter> {
    Ok(match name {
        "none" => png::Filter::NoFilter,
        "sub" => png::Filter::Sub,
        "up" => png::Filter::Up,
        "avg" => png::Filter::Avg,
        "paeth" => png::Filter::Paeth,
        "adaptive" => png::Filter::Adaptive,
        "minentropy" => png::Filter::MinEntropy,
        _ => return Err(PyValueError::new_err(format!("unknown filter {name}"))),
    })
}

fn png_deflate(name: &str) -> PyResult<png::DeflateCompression> {
    Ok(match name {
        "none" => png::DeflateCompression::NoCompression,
        "fast" => png::DeflateCompression::FdeflateUltraFast,
        s if s.starts_with("zlib") => {
            let lvl: u8 = s[4..].parse().map_err(|_| PyValueError::new_err("zlibN"))?;
            png::DeflateCompression::Level(lvl)
        }
        _ => return Err(PyValueError::new_err(format!("unknown compression {name}"))),
    })
}

fn encode_png_raw(
    px: &[u8],
    w: usize,
    h: usize,
    c: usize,
    deflate: png::DeflateCompression,
    filter: png::Filter,
    text: &[(String, String)],
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(px.len() / 2 + 1024);
    {
        let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
        for (k, v) in text {
            enc.add_text_chunk(k.clone(), v.clone()).map_err(|e| e.to_string())?;
        }
        enc.set_color(if c == 4 { png::ColorType::Rgba } else { png::ColorType::Rgb });
        enc.set_depth(png::BitDepth::Eight);
        enc.set_deflate_compression(deflate);
        enc.set_filter(filter);
        let mut wr = enc.write_header().map_err(|e| e.to_string())?;
        wr.write_image_data(px).map_err(|e| e.to_string())?;
        wr.finish().map_err(|e| e.to_string())?;
    }
    Ok(out)
}

fn encode_mtpng_raw(px: &[u8], w: usize, h: usize, c: usize, level: &str, threads: usize) -> Result<Vec<u8>, String> {
    use mtpng::encoder::{Encoder, Options};
    use mtpng::{ColorType, CompressionLevel, Header};
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?;
    let mut opts = Options::new();
    opts.set_thread_pool(&pool).map_err(|e| e.to_string())?;
    opts.set_chunk_size(64 * 1024).map_err(|e| e.to_string())?;
    opts.set_compression_level(match level {
        "fast" => CompressionLevel::Fast,
        "high" => CompressionLevel::High,
        _ => CompressionLevel::Default,
    })
    .map_err(|e| e.to_string())?;
    let mut hdr = Header::new();
    hdr.set_size(w as u32, h as u32).map_err(|e| e.to_string())?;
    hdr.set_color(if c == 4 { ColorType::TruecolorAlpha } else { ColorType::Truecolor }, 8)
        .map_err(|e| e.to_string())?;
    let mut enc = Encoder::new(Vec::with_capacity(px.len() / 2), &opts);
    enc.write_header(&hdr).map_err(|e| e.to_string())?;
    enc.write_image_rows(px).map_err(|e| e.to_string())?;
    enc.finish().map_err(|e| e.to_string())
}

fn encode_jpeg_raw(px: &[u8], w: usize, h: usize, c: usize, quality: u8) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(px.len() / 8);
    let enc = jpeg_encoder::Encoder::new(&mut out, quality);
    let ct = if c == 4 { jpeg_encoder::ColorType::Rgba } else { jpeg_encoder::ColorType::Rgb };
    enc.encode(px, w as u16, h as u16, ct).map_err(|e| e.to_string())?;
    Ok(out)
}

fn encode_webp_ll_raw(px: &[u8], w: usize, h: usize, c: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(px.len() / 3);
    let enc = image_webp::WebPEncoder::new(&mut out);
    let ct = if c == 4 { image_webp::ColorType::Rgba8 } else { image_webp::ColorType::Rgb8 };
    enc.encode(px, w as u32, h as u32, ct).map_err(|e| e.to_string())?;
    Ok(out)
}

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

// ---------------------------------------------------------------- python API

/// PNG via the `png` crate. compression: none|fast|zlib1..zlib9, filter: none|sub|up|avg|paeth|adaptive|minentropy
#[pyfunction]
#[pyo3(signature = (arr, compression="fast", filter="up"))]
fn encode_png<'py>(py: Python<'py>, arr: PyReadonlyArray3<'py, u8>, compression: &str, filter: &str) -> PyResult<Bound<'py, PyBytes>> {
    let (h, w, c) = shape_hw3(arr.shape())?;
    let (d, f) = (png_deflate(compression)?, png_filter(filter)?);
    let px = arr.as_slice()?;
    let out = py.detach(|| encode_png_raw(px, w, h, c, d, f, &[])).map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

/// Fused float[0,1] -> u8 -> PNG, the whole thing outside the GIL.
#[pyfunction]
#[pyo3(signature = (arr, compression="fast", filter="up"))]
fn encode_png_f32<'py>(py: Python<'py>, arr: PyReadonlyArray3<'py, f32>, compression: &str, filter: &str) -> PyResult<Bound<'py, PyBytes>> {
    let (h, w, c) = shape_hw3(arr.shape())?;
    let (d, f) = (png_deflate(compression)?, png_filter(filter)?);
    let src = arr.as_slice()?;
    let out = py
        .detach(|| {
            let mut px = vec![0u8; src.len()];
            f32_to_u8(src, &mut px);
            encode_png_raw(&px, w, h, c, d, f, &[])
        })
        .map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

/// Multi-threaded PNG for ONE image (mtpng: zlib on row chunks in parallel). level: fast|default|high
#[pyfunction]
#[pyo3(signature = (arr, level="fast", threads=4))]
fn encode_png_mt<'py>(py: Python<'py>, arr: PyReadonlyArray3<'py, u8>, level: &str, threads: usize) -> PyResult<Bound<'py, PyBytes>> {
    let (h, w, c) = shape_hw3(arr.shape())?;
    let px = arr.as_slice()?;
    let out = py.detach(|| encode_mtpng_raw(px, w, h, c, level, threads)).map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (arr, quality=95))]
fn encode_jpeg<'py>(py: Python<'py>, arr: PyReadonlyArray3<'py, u8>, quality: u8) -> PyResult<Bound<'py, PyBytes>> {
    let (h, w, c) = shape_hw3(arr.shape())?;
    let px = arr.as_slice()?;
    let out = py.detach(|| encode_jpeg_raw(px, w, h, c, quality)).map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

/// Lossless WebP (image-webp's fast encoder).
#[pyfunction]
fn encode_webp_lossless<'py>(py: Python<'py>, arr: PyReadonlyArray3<'py, u8>) -> PyResult<Bound<'py, PyBytes>> {
    let (h, w, c) = shape_hw3(arr.shape())?;
    let px = arr.as_slice()?;
    let out = py.detach(|| encode_webp_ll_raw(px, w, h, c)).map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

/// Batch BxHxWxC float32 [0,1] (e.g. a VAE output moved to CPU) -> files, in parallel with rayon.
/// format: png|jpeg|webp. Returns the byte size of each file.
#[pyfunction]
#[pyo3(signature = (batch, paths, format="png", compression="fast", filter="up", quality=95))]
fn save_batch_f32<'py>(
    py: Python<'py>,
    batch: PyReadonlyArray4<'py, f32>,
    paths: Vec<String>,
    format: &str,
    compression: &str,
    filter: &str,
    quality: u8,
) -> PyResult<Vec<usize>> {
    let s = batch.shape();
    let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
    if paths.len() != b {
        return Err(PyValueError::new_err("len(paths) != batch size"));
    }
    if c != 3 && c != 4 {
        return Err(PyValueError::new_err("channels must be 3 or 4"));
    }
    let (d, f) = (png_deflate(compression)?, png_filter(filter)?);
    let fmt = format.to_string();
    let src = batch.as_slice()?;
    let n = h * w * c;
    py.detach(|| {
        src.par_chunks(n)
            .zip(paths.par_iter())
            .map(|(img, path)| {
                let mut px = vec![0u8; n];
                f32_to_u8(img, &mut px);
                let bytes = match fmt.as_str() {
                    "jpeg" => encode_jpeg_raw(&px, w, h, c, quality),
                    "webp" => encode_webp_ll_raw(&px, w, h, c),
                    _ => encode_png_raw(&px, w, h, c, d, f, &[]),
                }
                .map_err(err)?;
                let mut fh = std::fs::File::create(path).map_err(|e| PyIOError::new_err(e.to_string()))?;
                fh.write_all(&bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
                Ok(bytes.len())
            })
            .collect::<PyResult<Vec<usize>>>()
    })
}

/// Encode + write one u8 image to disk with tEXt chunks (ComfyUI keeps prompt/workflow JSON there).
/// format: png|webp. Everything (encode + file write) happens outside the GIL.
#[pyfunction]
#[pyo3(signature = (arr, path, format="png", compression="fast", filter="up", text=None))]
fn save<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray3<'py, u8>,
    path: String,
    format: &str,
    compression: &str,
    filter: &str,
    text: Option<Vec<(String, String)>>,
) -> PyResult<usize> {
    let (h, w, c) = shape_hw3(arr.shape())?;
    let (d, f) = (png_deflate(compression)?, png_filter(filter)?);
    let webp = format == "webp";
    let text = text.unwrap_or_default();
    let px = arr.as_slice()?;
    py.detach(|| {
        let bytes = if webp { encode_webp_ll_raw(px, w, h, c) } else { encode_png_raw(px, w, h, c, d, f, &text) }.map_err(err)?;
        std::fs::write(&path, &bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(bytes.len())
    })
}

/// float32 [0,1] HxWxC -> uint8 numpy (parallel over rows, GIL released).
#[pyfunction]
#[pyo3(signature = (arr, threads=true))]
fn to_u8<'py>(py: Python<'py>, arr: PyReadonlyArray3<'py, f32>, threads: bool) -> PyResult<Bound<'py, numpy::PyArray3<u8>>> {
    let (h, w, c) = shape_hw3(arr.shape())?;
    let src = arr.as_slice()?;
    let px = py.detach(|| {
        let mut px = vec![0u8; src.len()];
        if threads {
            px.par_chunks_mut(w * c * 16).zip(src.par_chunks(w * c * 16)).for_each(|(d, s)| f32_to_u8(s, d));
        } else {
            f32_to_u8(src, &mut px);
        }
        px
    });
    let a = numpy::PyArray1::from_vec(py, px);
    Ok(a.reshape([h, w, c])?)
}

#[pymodule]
fn fastsave(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode_png, m)?)?;
    m.add_function(wrap_pyfunction!(encode_png_f32, m)?)?;
    m.add_function(wrap_pyfunction!(encode_png_mt, m)?)?;
    m.add_function(wrap_pyfunction!(encode_jpeg, m)?)?;
    m.add_function(wrap_pyfunction!(encode_webp_lossless, m)?)?;
    m.add_function(wrap_pyfunction!(save_batch_f32, m)?)?;
    m.add_function(wrap_pyfunction!(to_u8, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    Ok(())
}
