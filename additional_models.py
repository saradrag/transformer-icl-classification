from functools import partial
from typing import Optional
from jax import Array
import jax
import jax.numpy as jnp
import jax.nn as jnn
import equinox as eqx

from metrics import ce, mse
from models import MergedTokensClassifier


class kernel_gd(eqx.Module):
    """One step of kernel regression
    Note: Currently works only for classification"""
    
    lr: float
    tmp: float
    loss: Optional[float]
    losses_matrix: Optional[Array]
    
    @staticmethod
    def get_loss(X, y, lr, tmp):
        xq = X[-1:]
        dists = jax.vmap(lambda x: jnp.sum((x-xq)**2))(X[:-1]) # (num_samples,)
        vals = 1/len(y[0]) * jnp.ones(y[:-1].shape) - y[:-1]
        kqs = jnp.exp(-1 / 2 / tmp * dists)
        pred = - lr / (len(X)-1) * jnp.einsum('cl, c->l', vals, kqs) #jnp.sum(vals * kqs, axis=0)
        return ce(pred[None, :], y[-1:])
    
    @staticmethod
    def fwd_fn(model, x, y, **kwargs):
        return {'out': model(examples=x, labels=y)}
    
    @staticmethod
    def find_tmp_lr(tmp, lr, eval_data):
        if lr is None: lr_scan_range = jnp.logspace(0, 3, num=100)
        else: lr_scan_range = [lr]
        
        if tmp is None: tmp_scan_range = jnp.logspace(-3, 2, num=100)
        else: tmp_scan_range = [tmp]
        
        if (lr is None) or (tmp is None):
            print("Doing search for optimal learning rate and temperature for gradient descent")
            assert eval_data is not None, "Need to provide data for the grid search"
            
            def eval_lr_tmp(lr, tmp):
                return  jnp.mean(jax.vmap(partial(kernel_gd.get_loss, lr=lr, tmp=tmp))(X=eval_data['examples'], y=eval_data['labels']))
        
            losses_matrix = []
            for lr in lr_scan_range:
                losses_matrix.append([])
                for tmp in tmp_scan_range:
                    losses_matrix[-1].append(eval_lr_tmp(lr, tmp))
            losses_matrix = jnp.array(losses_matrix)
            i, j = jnp.unravel_index(jnp.argmin(losses_matrix), losses_matrix.shape)
            opt_lr, opt_tmp = lr_scan_range[i], tmp_scan_range[j]
            print(f"Found optimal learning rate: {opt_lr}, and optimal temperature: {opt_tmp}")
            return opt_tmp, opt_lr, losses_matrix[i, j], losses_matrix
            
        else: return tmp, lr, None, None
    
    def __init__(self, lr=None, tmp=None, eval_data=None):
        super().__init__()
        self.tmp, self.lr, self.loss, self.losses_matrix = kernel_gd.find_tmp_lr(tmp, lr, eval_data)
    
    def __call__(self, examples: Array, labels: Array, **kwargs):
        xq = examples[-1:]
        dists = jax.vmap(lambda x: jnp.sum((x-xq)**2))(examples[:-1]) # (num_samples,)
        vals = 1/len(labels[0]) * jnp.ones(labels[:-1].shape) - labels[:-1]
        kqs = jnp.exp(-1 / 2 / self.tmp * dists)
        pred = - self.lr / (len(examples)-1) * jnp.einsum('cl, c->l', vals, kqs)
        return pred[None, :]


class constants_fit(eqx.Module):
    """Fitting the optimal c_sigma and c_eta
    Note: Currently works only for classification"""
    
    c_sigma: float
    c_eta: float
    loss: Optional[float]
    losses_matrix: Optional[Array]
    
    @staticmethod
    def get_loss(X, y, c_sigma, c_eta, dots):
        attn = jnn.softmax(c_sigma / jnp.sqrt(len(X[-1])+len(y[-1])) * dots) # (num_samples,)
        vals = c_eta * y[:-1]
        pred = jnp.sum(attn[:, None] * vals, axis=0)
        return ce(pred[None, :], y[-1:])
    
    @staticmethod
    def fwd_fn(model, x, y, **kwargs):
        return {'out': model(examples=x, labels=y)}
    
    @staticmethod
    def find_constants(c_sigma, c_eta, eval_data, c_sigma_low, c_sigma_high, c_eta_low, c_eta_high, num):
        if c_sigma is None: c_sigma_scan_range = jnp.logspace(c_sigma_low, c_sigma_high, num=num)
        else: c_sigma_scan_range = [c_sigma]
        
        if c_eta is None: c_eta_scan_range = jnp.logspace(c_eta_low, c_eta_high, num=num)
        else: c_eta_scan_range = [c_eta]
        
        if (c_sigma is None) or (c_eta is None):
            print("Doing search for optimal c_sigma and c_eta")
            assert eval_data is not None, "Need to provide data for the grid search"
            
            X = eval_data['examples']
            xq = X[:, -1]
            dots = jnp.einsum('Nnd, Nd->Nn', X[:,:-1], xq)
            def eval_constants(c_sigma, c_eta):
                return  jnp.mean(jax.vmap(partial(constants_fit.get_loss, c_sigma=c_sigma, c_eta=c_eta))(X=X, y=eval_data['labels'], dots=dots))
        
            losses_matrix = []
            
            for c_sigma in c_sigma_scan_range:
                losses_matrix.append([])
                for c_eta in c_eta_scan_range:
                    losses_matrix[-1].append(eval_constants(c_sigma, c_eta))
            losses_matrix = jnp.array(losses_matrix)
            i, j = jnp.unravel_index(jnp.argmin(losses_matrix), losses_matrix.shape)
            opt_c_sigma, opt_c_eta = c_sigma_scan_range[i], c_eta_scan_range[j]
            print(f"Found optimal c_sigma: {opt_c_sigma}, and optimal c_eta: {opt_c_eta}")
            return opt_c_sigma, opt_c_eta, losses_matrix[i, j], losses_matrix
            
        else: return c_sigma, c_eta, None, None
    
    def __init__(self, c_sigma=None, c_eta=None, eval_data=None, c_sigma_low=-1, c_sigma_high=2, c_eta_low=-1, c_eta_high=2, num=100):
        super().__init__()
        
        self.c_sigma, self.c_eta, self.loss, self.losses_matrix = constants_fit.find_constants(c_sigma, c_eta, eval_data, c_sigma_low, c_sigma_high, c_eta_low, c_eta_high, num)
    
    def __call__(self, examples: Array, labels: Array, **kwargs):
        xq = examples[-1]
        attn = jnn.softmax(self.c_sigma / jnp.sqrt(len(xq)+len(labels[-1])) * jnp.einsum('nd, d->n', examples[:-1], xq)) # (num_samples,)
        vals = self.c_eta * labels[:-1]
        pred = jnp.sum(attn[:, None] * vals, axis=0)
        return pred[None, :]


class nearest_neighbor(eqx.Module):
    """Nearest neighbor model"""
    
    k: int
    
    @staticmethod
    def fwd_fn(model, x, y, **kwargs):
        return {'out': model(examples=x, labels=y)}
    
    def __init__(self, k=1):
        super().__init__()
        self.k = k
    
    def __call__(self, examples: Array, labels: Array, **kwargs):
        xq = examples[-1]
        xs = examples[:-1]
        dists = jnp.linalg.norm(xs - xq[None, :], axis=-1)
        topk_idx = jnp.argsort(dists)[:self.k]
        return 1000*jnp.mean(labels[topk_idx], axis=-2)[None, :]
        
        
class gd(eqx.Module):
    """One step of gradient descent
    Works both for regression and classification"""
    
    lr: float
    loss: Optional[float]
    losses_matrix: Optional[Array]
    classification: bool
    
    @staticmethod
    def get_loss(X, y, lr, classification):
        loss_fn = ce if classification else mse
        xq = X[-1:, :]
        def loss(w_, x_, y_):
            y_pred = jnp.einsum('sd,dc->sc', x_[:-1, :], w_)
            return jnp.mean(loss_fn(y_pred, y_[:-1, :]))
        w0 = jnp.zeros((X.shape[-1], y.shape[-1]))
        w1 = w0 - lr * jax.grad(loss, argnums=0)(w0, X, y)
        pred_y = jnp.einsum('bd,dc->bc', xq, w1)
        y = y[-1:, :]
        return loss_fn(pred_y, y)
    
    @staticmethod
    def fwd_fn(model, x, y, **kwargs):
        return {'out': model(examples=x, labels=y)}
    
    @staticmethod
    def find_lr(lr, eval_data, classification):
        if lr is None: 
            lr_scan_range = jnp.logspace(0, 2.5, num=100)
            print("Doing search for optimal learning rate for gradient descent")
            assert eval_data is not None, "Need to provide data for the grid search"
            
            def eval_lr(lr):
                return  jnp.mean(jax.vmap(partial(gd.get_loss, lr=lr, classification=classification))(X=eval_data['examples'], y=eval_data['labels']))
        
            losses_matrix = []
            for lr in lr_scan_range:
                losses_matrix.append(eval_lr(lr))
            losses_matrix = jnp.array(losses_matrix)
            i = jnp.argmin(losses_matrix)
            opt_lr = lr_scan_range[i]
            print(f"Found optimal learning rate: {opt_lr}")
            return opt_lr, losses_matrix[i], losses_matrix
            
        else: return lr, None, None
    
    def __init__(self, lr=None, eval_data=None, classification=True):
        super().__init__()
        self.classification = classification
        self.lr, self.loss, self.losses_matrix = gd.find_lr(lr, eval_data, classification)
    
    def __call__(self, examples: Array, labels: Array, **kwargs):
        loss_fn = ce if self.classification else mse
        xq = examples[-1:, :]
        
        def loss(w_, x_, y_):
            y_pred = jnp.einsum('sd,dc->sc', x_[:-1, :], w_)
            return jnp.mean(loss_fn(y_pred, y_[:-1, :]))
        
        w0 = jnp.zeros((examples.shape[-1], labels.shape[-1]))
        w1 = w0 - self.lr * jax.grad(loss, argnums=0)(w0, examples, labels)
        pred = jnp.einsum('d,dc->c', xq[0], w1)
        return pred[None, :]