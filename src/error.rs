//! Structured error types for `stationary-stepdown`.

use std::fmt;

/// Error variants returned by library routines and CLI parsing.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// Input contains NaN or infinite floating-point values.
    NonFiniteInput {
        context: String,
    },
    /// Input dimensions are empty or inconsistent.
    InvalidDimension {
        message: String,
    },
    /// A hyperparameter or configuration option is out of valid domain.
    InvalidParameter {
        parameter: String,
        message: String,
    },
    /// A hypothesis series has zero HAC variance while its sample mean differs from the null.
    ZeroVariance {
        hypothesis: usize,
    },
    /// Malformed or unexpected JSON input.
    JsonError {
        message: String,
    },
}

impl Error {
    /// Stable machine-readable error code for JSON CLI diagnostics.
    pub fn code(&self) -> &'static str {
        match self {
            Error::NonFiniteInput { .. } => "NON_FINITE_INPUT",
            Error::InvalidDimension { .. } => "INVALID_DIMENSION",
            Error::InvalidParameter { .. } => "INVALID_PARAMETER",
            Error::ZeroVariance { .. } => "ZERO_VARIANCE",
            Error::JsonError { .. } => "JSON_ERROR",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NonFiniteInput { context } => {
                write!(f, "non-finite floating-point value (NaN or Inf) in {context}")
            }
            Error::InvalidDimension { message } => write!(f, "invalid dimension: {message}"),
            Error::InvalidParameter { parameter, message } => {
                write!(f, "invalid parameter `{parameter}`: {message}")
            }
            Error::ZeroVariance { hypothesis } => {
                write!(
                    f,
                    "zero HAC variance with non-zero null deviation for hypothesis {hypothesis}"
                )
            }
            Error::JsonError { message } => write!(f, "JSON parse/schema error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

/// Convenience result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;
