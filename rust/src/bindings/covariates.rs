//! Python bindings of the covariate-shaped generators.

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::batch;

/// One series from batch generator `gen_type`: the kernels' parameters have a
/// single layout, checked and read by the batch dispatcher.
fn draw(
    py: Python<'_>,
    gen_type: i32,
    length: i32,
    params: Vec<f64>,
    seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    if length <= 0 {
        return Err(PyValueError::new_err("length must be > 0"));
    }
    let mut out = vec![0.0; length as usize];
    py.detach(|| batch::dispatch_generator(gen_type, &mut out, &params, &[], seed))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out).into())
}

#[pyfunction]
pub fn event(
    py: Python<'_>,
    length: i32,
    params: Vec<f64>,
    seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    draw(py, batch::GEN_EVENT, length, params, seed)
}

#[pyfunction]
pub fn step(
    py: Python<'_>,
    length: i32,
    params: Vec<f64>,
    seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    draw(py, batch::GEN_STEP, length, params, seed)
}

#[pyfunction]
pub fn price(
    py: Python<'_>,
    length: i32,
    params: Vec<f64>,
    seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    draw(py, batch::GEN_PRICE, length, params, seed)
}

#[pyfunction]
pub fn schedule(
    py: Python<'_>,
    length: i32,
    params: Vec<f64>,
    seed: u64,
) -> PyResult<Py<PyArray1<f64>>> {
    draw(py, batch::GEN_SCHEDULE, length, params, seed)
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "covariates")?;
    m.add_function(wrap_pyfunction!(event, &m)?)?;
    m.add_function(wrap_pyfunction!(step, &m)?)?;
    m.add_function(wrap_pyfunction!(price, &m)?)?;
    m.add_function(wrap_pyfunction!(schedule, &m)?)?;
    parent.add_submodule(&m)?;
    parent
        .py()
        .import("sys")?
        .getattr("modules")?
        .set_item("synforecast._lib.covariates", &m)?;
    Ok(())
}
