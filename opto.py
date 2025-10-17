'''
This file contains argparse options and forward function
constructors for all artificial optogenetics experiments involving
clamping throughout training.

See artificial_optogenetics_guide.md for more information
'''

import numpy as np
from functools import partial
import argparse
import pdb
import json

import jax
import jax.nn as jnn
import jax.numpy as jnp

import equinox as eqx
import equinox.nn as enn

import models
import main_utils
from gd_utils import create_perfect_weights

def add_args_to_parser(parser):
  #Linear transformer
  parser.add_argument('--opto_lin_lr', action='store_true', help="Linear self-attention implementing gd with specified lr.")
  parser.add_argument('--opto_lr_gd', default=None, type=float, help="Learning rate for the gd transformer.")
  
  #Softmax transformer
  parser.add_argument('--opto_sfmx_lr_tmp', action='store_true', help="Softmax self-attention implementing kernel gd with specified lr and tmp.")
  parser.add_argument('--opto_lr_ker_gd', default=None, type=float, help="Learning rate for the kernel gd transformer.")
  parser.add_argument('--opto_tmp_ker_gd', default=None, type=float, help="Temperature for the kernel gd transformer.")
  
  #Fixed tmp
  parser.add_argument('--opto_sfmx_fixed_tmp', action='store_true', help="Softmax self-attention with fixed temperature.")
  parser.add_argument('--opto_fixed_tmp', default=None, type=float, help="Temperature value for the fixed temperature transformer.")
  
  parser.add_argument('--opto_sfmx_fixed_tmp_2', action='store_true', help="Softmax self-attention with fixed temperature.")
  parser.add_argument('--opto_fixed_tmp_2', default=None, type=float, help="Temperature for the fixed temperature transformer.")
  
  #Induction head and previous token head
  parser.add_argument('--opto_prev_token_head', action='store_true', help="The first layer has previous token attention pattern.")
  parser.add_argument('--opto_induction_head',  action='store_true', help="The second layer has induction head behaviour.")
  
def get_default_cache_and_mask(depth):
  '''
  Creates a default cache.

  Note we could also use jnp.zeros_like on the first pass of
  the model. Since we may not always do two passes (e.g. when
  just fixing a single head to be an induction head), we found
  this method useful.
  '''
  cache = dict()
  cache_mask = dict()
  cache.setdefault('transformer_output', dict()).setdefault(
                    'block_outputs', 
                    [dict(attn_output=dict()) for i in range(depth)]
                    )
  cache_mask.setdefault('transformer_output', dict()).setdefault(
                        'block_outputs', 
                        [dict(attn_output=dict()) for i in range(depth)]
                        )
  return cache, cache_mask

def add_defaults_if_not_present(opts):
  '''
  Method that adds default arguments for opto to a parser output. Useful
  for restoring from older model configs (that were trained without opto 
  or with older opto arguments)
  '''
  parser = argparse.ArgumentParser()
  add_args_to_parser(parser)
  defaults = vars(parser.parse_args([]))
  to_modify = vars(opts)
  for k in defaults:
    if k not in to_modify:
      to_modify[k] = defaults[k]

def default_model_fwd_fn(model, x, y, key):
  '''
  Default forward function, used to match signature that is returned by make_fn_from_opts
  '''
  return model.call_with_all_aux(examples=x, labels=y, key=key, cache=dict(), cache_mask=dict())

def make_fn_from_opts(opts, default_fn=default_model_fwd_fn):
  '''
  The opts will be used as specified above

  Returns:
    A callable function that takes in model, single x, single y, single key
    and return call_with_all_aux output with the specified caching scheme.

    This forward function can then be vmapped to process batches of data.

    If no opto parameters are specified, this returns the dummy default_model_fwd_fn
  '''
  
  add_defaults_if_not_present(opts)
  
  if opts.opto_lin_lr:
    assert opts.opto_lr_gd is not None, "Learning rate not provided."
    def call(model, x, y, key):
      qkv_matrix, proj_matrix = create_perfect_weights(
        i_size=opts.X_dim, 
        o_size=opts.n_labels,
        c_sigma=1.0,
        c_eta=opts.opto_lr_gd/opts.eval_context_len)
      model = eqx.tree_at(lambda m: m.transformer.blocks[0].attn.qkv.weight, model, qkv_matrix)
      model = eqx.tree_at(lambda m: m.transformer.blocks[0].attn.proj.weight, model, proj_matrix)
      return model.call_with_all_aux(examples=x, labels=y, key=key, cache=dict(), cache_mask=dict())  
    return call
    
  elif opts.opto_sfmx_lr_tmp:
    assert (opts.opto_lr_ker_gd is not None) and (opts.opto_tmp_ker_gd), "Learning rate or temperature not provided."
    def call(model, x, y, key):
      return model.call_with_all_aux(examples=x, labels=y, key=key, cache=dict(), cache_mask=dict())  
    return call
    
  elif opts.opto_sfmx_fixed_tmp:
    assert opts.opto_fixed_tmp is not None, "Temperature not provided."
    def call(model, x, y, key):
      qkv_matrix_perf, _ = create_perfect_weights(
        i_size=opts.X_dim, 
        o_size=opts.n_labels,
        c_sigma=jnp.sqrt(model.embed_dim)/opts.opto_fixed_tmp,
        c_eta=1.0)
      qkv_matrix = model.transformer.blocks[0].attn.qkv.weight
      qkv_matrix_perf = qkv_matrix_perf.at[-opts.d_model:,:].set(qkv_matrix[-opts.d_model:,:])
      model = eqx.tree_at(lambda m: m.transformer.blocks[0].attn.qkv.weight, model, qkv_matrix_perf)
      return model.call_with_all_aux(examples=x, labels=y, key=key, cache=dict(), cache_mask=dict())
    return call
  
  elif opts.opto_sfmx_fixed_tmp_2:
    assert opts.opto_fixed_tmp_2 is not None, "Temperature not provided."
    def call(model, x, y, key):
      cache, cache_mask = get_default_cache_and_mask(1)
      qkv_matrix_perf, _ = create_perfect_weights(
        i_size=opts.X_dim, 
        o_size=opts.n_labels,
        c_sigma=jnp.sqrt(model.embed_dim)/opts.opto_fixed_tmp_2,
        c_eta=1.0)
      q, k, _ = jnp.reshape(qkv_matrix_perf, (3, opts.d_model, opts.d_model))
      qx = jnp.concatenate((x, jnp.zeros_like(y)), axis=-1) @ q.transpose()
      kx = jnp.concatenate((x, jnp.zeros_like(y)), axis=-1) @ k.transpose()
      cache['transformer_output']['block_outputs'][0]['attn_output']['q'] = qx[None, None, :, :]
      cache['transformer_output']['block_outputs'][0]['attn_output']['k'] = kx[None, None, :-1, :]
      cache_mask['transformer_output']['block_outputs'][0]['attn_output']['q'] = jnp.ones_like(qx[None, None, :, :], dtype=bool)
      cache_mask['transformer_output']['block_outputs'][0]['attn_output']['k'] = jnp.ones_like(kx[None, None, :-1, :], dtype=bool)
      return model.call_with_all_aux(examples=x, labels=y, key=key, cache=cache, cache_mask=cache_mask)
    return call
  
  elif opts.opto_prev_token_head:
    def call(model, x, y, key):
      depth = 2
      num_heads = 1
      context_len = x.shape[0] * 2
      prev_token_pattern = jnp.zeros((context_len, context_len)).at[1:,:-1].set(jnp.eye(context_len-1)).at[0,0].set(1)
      cache, cache_mask = get_default_cache_and_mask(depth)
      cache['transformer_output']['block_outputs'][0]['attn_output'].setdefault('attn_scores', jnp.zeros((1, num_heads, context_len, context_len)))
      cache['transformer_output']['block_outputs'][0]['attn_output']['attn_scores'] = cache['transformer_output']['block_outputs'][0]['attn_output']['attn_scores'].at[0,jnp.array(range(num_heads)),:,:].set(prev_token_pattern)

      cache_mask['transformer_output']['block_outputs'][0]['attn_output'].setdefault('attn_scores', jnp.zeros((1, num_heads, context_len, context_len), dtype=bool))
      cache_mask['transformer_output']['block_outputs'][0]['attn_output']['attn_scores'] = cache_mask['transformer_output']['block_outputs'][0]['attn_output']['attn_scores'].at[0,jnp.array(range(num_heads)),:,:].set(True)
      return model.call_with_all_aux(examples=x, labels=y, key=key, cache=cache, cache_mask=cache_mask)  
    return call
  
  elif opts.opto_induction_head:
    def call(model, x, y, key):
      depth = 2
      num_heads = 1
      context_len = x.shape[0] * 2
      num_classes = y.shape[-1]
      model_dim = model.embed_dim
      base_cache = model.call_with_all_aux(examples=x, labels=y, key=key, cache=dict(), cache_mask=dict())
      attn_score_q = base_cache['transformer_output']['block_outputs'][0]['attn_output']['attn_scores'][0,0,-1,1::2]
      values = base_cache['transformer_output']['block_outputs'][0]['attn_output']['v'][0,0,1::2, -num_classes:]
      output_value = jnp.sum(values*attn_score_q[:, None], axis=-2)
      cache, cache_mask = get_default_cache_and_mask(depth)
      cache['transformer_output']['block_outputs'][1]['attn_output'].setdefault('out', jnp.zeros((context_len, model_dim)))
      cache['transformer_output']['block_outputs'][1]['attn_output']['out'] = cache['transformer_output']['block_outputs'][1]['attn_output']['out'].at[-1, -num_classes:].set(output_value)

      cache_mask['transformer_output']['block_outputs'][1]['attn_output'].setdefault('out', jnp.zeros((context_len, model_dim), dtype=bool))
      cache_mask['transformer_output']['block_outputs'][1]['attn_output']['attn_scores'] = cache_mask['transformer_output']['block_outputs'][1]['attn_output']['out'].at[-1,-num_classes:].set(True)
      return model.call_with_all_aux(examples=x, labels=y, key=key, cache=cache, cache_mask=cache_mask)  
    return call
    
  else:
    return default_fn