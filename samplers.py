'''
This file contains all utils to construct data samplers for
our synthetic datasets.
'''

import pdb
from typing import Any
from typing import Sequence
from typing import Union
from typing import Callable
from typing import Optional
from nptyping import NDArray
from nptyping import Int
from jax import Array

from enum import IntEnum
from enum import unique
from functools import partial

import jax
from jax import numpy as jnp


def make_regression_sampler(
  n_labels: int,
  context_len: int,
  n_samples: int,
  X_dim: int,
  noise_scale: float = 0.0,
  w_scale: float = 1.0,
  input_range: float = 1.0
  ):
  """Build a function which samples data as specified.
  """
  def sample(key: Array):
    X_key, W_key = jax.random.split(key)
    X = jax.random.uniform(X_key, (n_samples, context_len + 1, X_dim), minval=-input_range/2, maxval=input_range/2)
    #X = X / jnp.linalg.norm(X, axis=2, keepdims=True)
    W = jax.random.normal(W_key, (n_samples, X_dim, n_labels))
    #W = W / jnp.linalg.norm(W, axis=1, keepdims=True)
    Y = jnp.einsum("ijk, ikn -> ijn", X, W)
    
    if noise_scale > 0:
      _, noise_key = jax.random.split(key)
      Y = Y + noise_scale * jax.random.normal(noise_key, Y.shape)
      
    return {'examples': X, 'labels': Y}
  return sample


def make_classification_sampler(
  n_labels: int,
  context_len: int,
  n_samples: int,
  X_dim: int,
  noise_scale: float = 0.0
  ):
  """Build a function which samples data as specified.
  """
  def sample(key: Array):
    X_key, W_key = jax.random.split(key)
    X = jax.random.normal(X_key, (n_samples, context_len + 1, X_dim))
    X = X / jnp.linalg.norm(X, axis=2, keepdims=True)
    W = jax.random.normal(W_key, (n_samples, X_dim, n_labels))
    W = W / jnp.linalg.norm(W, axis=1, keepdims=True)
    Y = jnp.einsum("ijk, ikn -> ijn", X, W)
    
    if noise_scale is not None:
      _, noise_key = jax.random.split(key)
      Y = Y + noise_scale * jax.random.normal(noise_key, Y.shape)
      
    return {'examples': X, 'labels': jnp.eye(n_labels)[jnp.argmax(Y, axis=-1)], 'vectors': W}
  return sample


def make_balanced_classification_sampler(
  n_labels: int,
  context_len: int,
  n_samples: int,
  X_dim: int,
  noise_scale: float = 0.0
  ):
  """Build a function which samples data as specified.
  """
  def sample(key: Array):
    X_key, W_key = jax.random.split(key)
    X = jax.random.normal(X_key, (n_samples, n_labels * 10 * context_len, X_dim))
    X = X / jnp.linalg.norm(X, axis=2, keepdims=True)
    W = jax.random.normal(W_key, (n_samples, X_dim, n_labels))
    W = W / jnp.linalg.norm(W, axis=1, keepdims=True)
    Y = jnp.einsum("ijk, ikn -> ijn", X, W)
    X_query = jax.random.normal(X_key, (n_samples, 1, X_dim))
    X_query = X_query / jnp.linalg.norm(X_query, axis=2, keepdims=True)
    Y_query = jnp.eye(n_labels)[jnp.argmax(jnp.einsum("nsd, ndl -> nsl", X_query, W), axis=-1)]
    
    if noise_scale is not None:
      _, noise_key = jax.random.split(key)
      Y = Y + noise_scale * jax.random.normal(noise_key, Y.shape)
        
    labels = jnp.argmax(Y, axis=-1) # (n_samples, _ * cont_len)
    per_label = [labels==i for i in range(n_labels)] # (n_labels, n_samples, _ * cont_len)
    per_label = [per_label[i] & (jnp.cumsum(per_label[i], axis=-1)<=context_len/n_labels) for i in range(n_labels)] # (n_labels, n_samples, _ * cont_len)
    
    mask = jnp.any(jnp.array(per_label), axis=0)
    
    #X, Y = X[mask].reshape(n_samples, context_len//n_labels *n_labels, X_dim), Y[mask].reshape(n_samples, context_len//n_labels *n_labels, n_labels)
    X = X[jnp.arange(n_samples)[:, None], jnp.argsort(mask)[:, - (context_len//n_labels)*n_labels:]]
    Y = Y[jnp.arange(n_samples)[:, None], jnp.argsort(mask)[:, - (context_len//n_labels)*n_labels:]]
    Y = jnp.eye(n_labels)[jnp.argmax(Y, axis=-1)]
    
    return {'examples': jnp.concatenate((X, X_query), axis=1), 'labels': jnp.concatenate((Y, Y_query), axis=1), 'vectors': W}
  return sample

def make_balanced_classification_queries_sampler(
  n_labels: int,
  context_len: int,
  n_samples: int,
  X_dim: int,
  noise_scale: float = 0.0
  ):
  """Build a function which samples data as specified.
  """
  def sample(key: Array):
    X_key, Xq_key, yq_key, W_key = jax.random.split(key, 4)
    X = jax.random.normal(X_key, (n_samples, n_labels*20*context_len, X_dim))
    X = X / jnp.linalg.norm(X, axis=2, keepdims=True)
    W = jax.random.normal(W_key, (n_samples, X_dim, n_labels))
    W = W / jnp.linalg.norm(W, axis=1, keepdims=True)
    Y = jnp.einsum("ijk, ikn -> ijn", X, W)
    X_qs = jax.random.normal(Xq_key, (n_samples, n_labels * 30, X_dim))
    X_qs = X_qs / jnp.linalg.norm(X_qs, axis=2, keepdims=True)
    q_labs = jax.random.randint(yq_key, (n_samples,), 0, 5)
    Y_qs = jnp.argmax(jnp.einsum("ijk, ikn -> ijn", X_qs, W), axis=-1)
    indices = jnp.argsort(jax.vmap(lambda y_qs, lab: y_qs==lab)(Y_qs, q_labs))[:, -1]
    X_q = X_qs[jnp.arange(n_samples), indices][:, None, :]
    Y_q = jnp.eye(n_labels)[Y_qs[jnp.arange(n_samples), indices]][:, None, :]
        
    labels = jnp.argmax(Y, axis=-1) # (n_samples, _ * cont_len)
    per_label = [labels==i for i in range(n_labels)] # (n_labels, n_samples, _ * cont_len)
    per_label = [per_label[i] & (jnp.cumsum(per_label[i], axis=-1)<=context_len/n_labels) for i in range(n_labels)] # (n_labels, n_samples, _ * cont_len)
    
    mask = jnp.any(jnp.array(per_label), axis=0)
    
    #X, Y = X[mask].reshape(n_samples, context_len//n_labels *n_labels, X_dim), Y[mask].reshape(n_samples, context_len//n_labels *n_labels, n_labels)
    X = X[jnp.arange(n_samples)[:, None], jnp.argsort(mask)[:, - (context_len//n_labels)*n_labels:]]
    Y = Y[jnp.arange(n_samples)[:, None], jnp.argsort(mask)[:, - (context_len//n_labels)*n_labels:]]
    Y = jnp.eye(n_labels)[jnp.argmax(Y, axis=-1)]
    
    return {'examples': jnp.concatenate((X, X_q), axis=1), 'labels': jnp.concatenate((Y, Y_q), axis=1), 'vectors': W}
  return sample

def make_adjustable_level_sampler(
  n_labels: int,
  context_len: int,
  n_samples: int,
  X_dim: int,
  low: float,
  high: float,
  noise_scale: float = 0.0
  ):
  """Build a function which samples data as specified.
  """
  def sample(key: Array):
    X_key, Xq_key, yq_key, W_key = jax.random.split(key, 4)
    X = jax.random.normal(X_key, (n_samples, n_labels*20*context_len, X_dim))
    X = X / jnp.linalg.norm(X, axis=2, keepdims=True)
    W = jax.random.normal(W_key, (10*n_samples, X_dim, n_labels))
    W = W / jnp.linalg.norm(W, axis=1, keepdims=True)

    mean_norms = jnp.linalg.norm(jnp.mean(W, axis=-1), axis=-1)
    mask = (mean_norms >= low) & (mean_norms < high)
    valid_idxs = jnp.where(mask, size=W.shape[0], fill_value=-1)[0]  # (N,)
    valid_idxs = valid_idxs[:n_samples]
    safe_valid_idxs = jnp.where(valid_idxs == -1, 0, valid_idxs)
    W_use = W[safe_valid_idxs]

    Y = jnp.einsum("ijk, ikn -> ijn", X, W_use)
    X_qs = jax.random.normal(Xq_key, (n_samples, n_labels * 30, X_dim))
    X_qs = X_qs / jnp.linalg.norm(X_qs, axis=2, keepdims=True)
    q_labs = jax.random.randint(yq_key, (n_samples,), 0, 5)
    Y_qs = jnp.argmax(jnp.einsum("ijk, ikn -> ijn", X_qs, W_use), axis=-1)
    indices = jnp.argsort(jax.vmap(lambda y_qs, lab: y_qs==lab)(Y_qs, q_labs))[:, -1]
    X_q = X_qs[jnp.arange(n_samples), indices][:, None, :]
    Y_q = jnp.eye(n_labels)[Y_qs[jnp.arange(n_samples), indices]][:, None, :]
        
    labels = jnp.argmax(Y, axis=-1) # (n_samples, _ * cont_len)
    per_label = [labels==i for i in range(n_labels)] # (n_labels, n_samples, _ * cont_len)
    per_label = [per_label[i] & (jnp.cumsum(per_label[i], axis=-1)<=context_len/n_labels) for i in range(n_labels)] # (n_labels, n_samples, _ * cont_len)

    mask = jnp.any(jnp.array(per_label), axis=0)

    #X, Y = X[mask].reshape(n_samples, context_len//n_labels *n_labels, X_dim), Y[mask].reshape(n_samples, context_len//n_labels *n_labels, n_labels)
    X = X[jnp.arange(n_samples)[:, None], jnp.argsort(mask)[:, - (context_len//n_labels)*n_labels:]]
    Y = Y[jnp.arange(n_samples)[:, None], jnp.argsort(mask)[:, - (context_len//n_labels)*n_labels:]]
    Y = jnp.eye(n_labels)[jnp.argmax(Y, axis=-1)]

    return {'examples': jnp.concatenate((X, X_q), axis=1), 'labels': jnp.concatenate((Y, Y_q), axis=1), 'vectors': W_use}
  return sample
    
    
def make_balanced_classification_fixed_classes_sampler(
  n_labels: int,
  context_len: int,
  n_samples: int,
  X_dim: int,
  noise_scale: float = 0.0,
  num_diff_sets: int = 1,
  class_vects_key = jax.random.PRNGKey(100),
  ):
  """Build a function which samples data as specified.
  """
  def sample(key: Array):
    X_key, Xq_key, yq_key = jax.random.split(key, 3)
    X = jax.random.normal(X_key, (n_samples, n_labels*20*context_len, X_dim))
    X = X / jnp.linalg.norm(X, axis=2, keepdims=True)
    W_ = jax.random.normal(class_vects_key, (num_diff_sets, X_dim, n_labels))
    W_ = W_ / jnp.linalg.norm(W_, axis=-2, keepdims=True)
    W = jnp.tile(W_, ((n_samples + num_diff_sets - 1)//num_diff_sets, 1, 1))[:n_samples]
    Y = jnp.einsum("ijk, ikn -> ijn", X, W)
    X_qs = jax.random.normal(Xq_key, (n_samples, n_labels * 30, X_dim))
    X_qs = X_qs / jnp.linalg.norm(X_qs, axis=2, keepdims=True)
    q_labs = jax.random.randint(yq_key, (n_samples,), 0, 5)
    Y_qs = jnp.argmax(jnp.einsum("ijk, ikn -> ijn", X_qs, W), axis=-1)
    indices = jnp.argsort(jax.vmap(lambda y_qs, lab: y_qs==lab)(Y_qs, q_labs))[:, -1]
    X_q = X_qs[jnp.arange(n_samples), indices][:, None, :]
    Y_q = jnp.eye(n_labels)[Y_qs[jnp.arange(n_samples), indices]][:, None, :]
        
    labels = jnp.argmax(Y, axis=-1) # (n_samples, _ * cont_len)
    per_label = [labels==i for i in range(n_labels)] # (n_labels, n_samples, _ * cont_len)
    per_label = [per_label[i] & (jnp.cumsum(per_label[i], axis=-1)<=context_len/n_labels) for i in range(n_labels)] # (n_labels, n_samples, _ * cont_len)
    
    mask = jnp.any(jnp.array(per_label), axis=0)
    
    #X, Y = X[mask].reshape(n_samples, context_len//n_labels *n_labels, X_dim), Y[mask].reshape(n_samples, context_len//n_labels *n_labels, n_labels)
    X = X[jnp.arange(n_samples)[:, None], jnp.argsort(mask)[:, - (context_len//n_labels)*n_labels:]]
    Y = Y[jnp.arange(n_samples)[:, None], jnp.argsort(mask)[:, - (context_len//n_labels)*n_labels:]]
    Y = jnp.eye(n_labels)[jnp.argmax(Y, axis=-1)]
    
    return {'examples': jnp.concatenate((X, X_q), axis=1), 'labels': jnp.concatenate((Y, Y_q), axis=1), 'vectors': W}
  return sample