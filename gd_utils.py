import jax
from jax import numpy as jnp


def create_perfect_weights(i_size, o_size, c_sigma, c_eta):
  """Create perfect weights for transformer classification"""
  # Value and projection matrices
  value_matrix = jnp.diag(jnp.concatenate([jnp.zeros(i_size), jnp.ones(o_size)], axis=0)) * jnp.sqrt(jnp.abs(c_eta))
  projection_matrix = value_matrix * jnp.sign(c_eta)

  # Query and Key matrix
  query_matrix = jnp.diag(jnp.concatenate([jnp.ones(i_size), jnp.zeros(o_size)], axis=0)) * jnp.sqrt(jnp.abs(c_sigma))
  key_matrix = query_matrix * jnp.sign(c_sigma)
  
  qkv_matrix = jnp.concatenate([query_matrix, key_matrix, value_matrix], axis=0)
  
  return qkv_matrix, projection_matrix