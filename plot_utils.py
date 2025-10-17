import os
import importlib
import numpy as np
import h5py as h5
from tqdm import tqdm
import equinox as eqx
import jax
import jax.numpy as jnp
from functools import partial
import copy

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import colormaps
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogFormatterMathtext
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D

import main_utils
import opto
import samplers
from metrics import ce, mse
from main import evaluate, eval_step
from additional_models import kernel_gd, constants_fit, gd, nearest_neighbor
from analyse import analyse


def get_run_defaults(run_dir):
    opts = main_utils.get_opts_from_json_file(f'{run_dir}/config.json')
    model = main_utils.get_model_from_opts(opts)
    fwd_fn = opto.make_fn_from_opts(opts)
    
    opt_state = main_utils.get_optimizer_from_opts(opts).init(eqx.filter(model, eqx.is_array))
    
    ckpt_fmt = {'iter': -1, 
                'seeds': {'eval_model_seed': jax.random.PRNGKey(0),
                          'train_data_seed': jax.random.PRNGKey(0),
                          'train_model_seed': jax.random.PRNGKey(0)}, 
                'opt_state': opt_state,
                'model': model}
    return fwd_fn, ckpt_fmt, opts

def get_model(run, base_folder, i=-1):
    fwd_fn, ckpt_fmt, opts = get_run_defaults(f'{base_folder}/{run}')
    ckpt_fname = sorted(os.listdir(f'{base_folder}/{run}/checkpoints/'))[i]
    ckpt = eqx.tree_deserialise_leaves(f'{base_folder}/{run}/checkpoints/{ckpt_fname}', ckpt_fmt)
    model = ckpt['model']
    loss_fn = ce if opts.classification else mse
    return {'model': model, 'fwd_fn': fwd_fn, 'loss_fn': loss_fn}
    
def get_eval_data(run, base_folder):
    _, _, opts = get_run_defaults(f'{base_folder}/{run}')
    
    eval_seed = jax.random.PRNGKey(opts.eval_seed)
    eval_data_seed, _, eval_model_seed = jax.random.split(eval_seed, 3)
    eval_sampler = jax.jit(samplers.make_balanced_classification_queries_sampler(opts.n_labels, opts.eval_context_len, opts.eval_n_samples, opts.X_dim, opts.eval_noise_scale))
    data = dict()
    data['eval'] = eval_sampler(eval_data_seed)

    return data, eval_model_seed

def plot_attention(run_dir, ckpt_fnames, qk_vmin=-1, qk_vmax=1, ov_vmin=-5, ov_vmax=5, block=0):
    fwd_fn, ckpt_fmt, opts = get_run_defaults(run_dir)
    n = len(ckpt_fnames)
    
    fig, axs = plt.subplots(2, n, figsize=(4 * n, 4 * 2))

    for i, ckpt_fname in enumerate(ckpt_fnames):
        
        ckpt = eqx.tree_deserialise_leaves(f'{run_dir}/checkpoints/{ckpt_fname}', ckpt_fmt)
        model = ckpt['model']
        qkv = model.transformer.blocks[block].attn.qkv.weight
        p = model.transformer.blocks[block].attn.proj.weight
        q, k, v = jnp.reshape(qkv, (3, -1, opts.d_model))
        qk = q.transpose() @ k
        pv = p @ v
        
        qk_img = axs[0,i].imshow(qk, vmin=qk_vmin, vmax=qk_vmax, cmap='coolwarm')
        vp_img = axs[1,i].imshow(pv, vmin=ov_vmin, vmax=ov_vmax, cmap='coolwarm')
        
    cbar = plt.colorbar(qk_img, ax=axs[0,:], orientation='vertical', fraction=0.02, pad=0.04)
    cbar2 = plt.colorbar(vp_img, ax=axs[1,:], orientation='vertical', fraction=0.02, pad=0.04)
    cbar.set_label('Color Intensity')
    cbar2.set_label('Color Intensity')
    plt.show()
    
def evaluate_at_query(cont_x, cont_y, model, x_query, key, fwd_fn):
    x = jax.vmap(lambda z: jnp.concatenate((cont_x, z[None, :]), axis=0))(x_query)
    y = jnp.repeat(jnp.concatenate((cont_y, jnp.zeros((1, cont_y.shape[1]))), axis=0)[None, :, :], x_query.shape[0], axis=0)
    keys = jax.random.split(key, x.shape[0])
    pred_y = jax.vmap(partial(fwd_fn, model=model))(x=x, y=y, key=keys)['out'][:, -1, :]
    pred_classes = jnp.argmax(pred_y, axis=-1)
    return pred_classes

def project(examples, w1, w2, norm1=False):
    w1w2 = w1.transpose() @ w2
    def pr(x):
        a1 = (x.transpose() @ w1 - x.transpose() @ w2 * w1w2)/(1- w1w2**2)
        a2 = (x.transpose() @ w2 - x.transpose() @ w1 * w1w2)/(1- w1w2**2)
        a = jnp.array([a1, a2])
        if norm1:
            a = a / jnp.linalg.norm(a, axis=-1, keepdims=True)
        return a

    return jax.vmap(pr)(examples)
    
def get_decision_boundary(run, base_folder, w1, w2, i, num_points=100):
    model_dict = get_model(run, base_folder)
    model, fwd_fn = model_dict['model'], model_dict['fwd_fn']
    data, eval_model_seed = get_eval_data(run)
    data = data['eval']
    W = data['vectors'][i]
    x = data['examples'][i][:-1, :]
    y = data['labels'][i][:-1, :]
    
    angles = jnp.linspace(0, 2 * jnp.pi, num_points, endpoint=False)
    x_coor = jnp.cos(angles)
    y_coor = jnp.sin(angles)
    x_query = jnp.einsum("h, s -> hs", x_coor, w1) + jnp.einsum("h, s -> hs", y_coor, w2)
    x_query = x_query / jnp.linalg.norm(x_query, axis=-1, keepdims=True)
    
    pred_classes = evaluate_at_query(x, y, model, x_query, eval_model_seed, fwd_fn)
    context_points = project(x, w1, w2)
    query_points = jnp.vstack((x_coor, y_coor)).transpose()
    true_classes = jnp.argmax(jnp.einsum("hs, sl-> hl", x_query, W), axis=-1)
    true_weights = project(W.transpose(-1,-2), w1, w2)

    return {
        'x': x,
        'y': y,
        'true_weights': true_weights,
        'x_query': x_query,
        'query_points': query_points,
        'context_points': context_points,
        'pred_classes': pred_classes,
        'true_classes': true_classes,
        'n_classes': model.num_classes,
    }
    
def plot_points(ax, examples, labels, arrows=[], cmap=plt.get_cmap('Set2', 5), s=15):
    
    colors = np.array([cmap(label) for label in labels])
    scatter = ax.scatter(examples[:, 0], examples[:, 1], c=colors,s=s)
    
    for j, arr in enumerate(arrows):
        ax.quiver(0, 0, arr[0], arr[1], angles='xy', scale_units='xy', scale=1, color=cmap(j), width=0.012)
        
    handles = [mpatches.Patch(color=cmap(i), label=f'Class {i}') for i in range(5)]
    
def plot_decision_boundary_from_points(run, w1, w2, i, num_points=100):
    r = get_decision_boundary(run, w1, w2, i, num_points=100)

    fig, axs = plt.subplots(1,1, figsize=(5, 5), sharex=True, sharey=True)
    cmap = matplotlib.colors.ListedColormap(["red","violet","royalblue", 'orange', 'limegreen'], name='from_list', N=None)
    #cmap = plt.get_cmap('Set1', r['n_classes']+2)
    
    plot_points(axs, r['context_points'], jnp.argmax(r['y'], axis=-1), r['true_weights'], cmap=cmap, s=50)

    ymin, ymax = -1,1
    axs.set_yticks(np.round(np.linspace(ymin, ymax, 3), 2))
    xmin, xmax = -1,1
    axs.set_xticks(np.round(np.linspace(xmin, xmax, 3), 2))
    axs.tick_params(axis='x', labelsize=15)
    axs.tick_params(axis='y', labelsize=15)

def get_decision_boundaries(models, fwd_fns, w1, w2, data, i, num_points=100):
    assert len(models)==len(fwd_fns), "Number of models provided doesn't match the number of fwd functions."
    W = data['vectors'][i]
    x = data['examples'][i][:-1, :]
    y = data['labels'][i][:-1, :]
    
    angles = jnp.linspace(0, 2 * jnp.pi, num_points, endpoint=False)
    x_coor = jnp.cos(angles)
    y_coor = jnp.sin(angles)
    x_query = jnp.einsum("h, s -> hs", x_coor, w1) + jnp.einsum("h, s -> hs", y_coor, w2)
    x_query = x_query / jnp.linalg.norm(x_query, axis=-1, keepdims=True)

    context_points = project(x, w1, w2)
    query_points = jnp.vstack((x_coor, y_coor)).transpose()
    true_classes = jnp.argmax(jnp.einsum("hs, sl-> hl", x_query, W), axis=-1)
    true_weights = project(W.transpose(-1,-2), w1, w2)

    pred_classes_list = []
    for model, fwd_fn in zip(models, fwd_fns):
        pred_classes_list.append(evaluate_at_query(x, y, model, x_query, jax.random.PRNGKey(10), fwd_fn))
        

    return {
        'x': x,
        'y': y,
        'true_weights': true_weights,
        'x_query': x_query,
        'query_points': query_points,
        'context_points': context_points,
        'pred_classes_list': pred_classes_list,
        'true_classes': true_classes,
        'n_classes': len(y[0]),
    }

def plot_decision_boundaries_from_points(models, fwd_fns, w1, w2, data, i, names, num_points=100):
    r = get_decision_boundaries(models, fwd_fns, w1, w2, data, i, num_points=100)

    fig, axs = plt.subplots(1,2+len(models), figsize=(5*(2+len(models))+2, 5), sharex=True, sharey=True)
    cmap = matplotlib.colors.ListedColormap(["red","violet","royalblue", 'orange', 'limegreen'], name='from_list', N=None)
    
    plot_points(axs[0], r['context_points'], jnp.argmax(r['y'], axis=-1), r['true_weights'], cmap=cmap, s=50)
    axs[0].set_title('Context samples', fontsize=30)
    axs[0].set_yticks([])
    axs[0].set_xticks([])

    plot_points(axs[1], r['query_points'], r['true_classes'], r['true_weights'], cmap=cmap, s=50)
    axs[1].set_title('Correct classes', fontsize=30)

    for i in range(len(models)):
        plot_points(axs[2+i], r['query_points'], r['pred_classes_list'][i], r['true_weights'], cmap=cmap, s=50)
        axs[2+i].set_title(f'{names[i]} pred', fontsize=30)

    handles = [mpatches.Patch(color=cmap(i), label=f'Class {i+1}') for i in range(r['n_classes'])]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(1.05, 0.5), fontsize=30)

def plot_decision_boundaries2(models, fwd_fns, w1_ind, w2_ind, data, i, make_orthog=False, num_points=100, names=None):
    W = data['vectors'][i]
    w1 = W[:, w1_ind]
    w2 = W[:, w2_ind]
    if make_orthog:
        u2 = w2 - jnp.dot(w1, w2) * w1
        w2 = u2 / jnp.linalg.norm(u2, axis=-1, keepdims=True)
    if names is None: names_ = [type(model).__name__ for model in models]
    else: names_ = copy.deepcopy(names)
    return plot_decision_boundaries_from_points(models, fwd_fns, w1, w2, data, i, num_points=num_points, names=names_)

def plot_circuit_dynamics(ax, run, start, end, step=1, no_y_axis=False, no_legend=False):
    qks = []
    ovs = []
    ind = range(start, end, step)
    for i in tqdm(ind):
        res = get_constants(run, i-start)
        qks.append(res['c_sigma'])
        ovs.append(res['c_eta'])
    ax.plot(ind, qks, label='c_σ')
    ax.plot(ind, ovs, label='c_η')
    ax.set_xlabel('Training steps')
    if not no_y_axis:
        ax.set_ylabel('Values of constants')
    if not no_legend:
        ax.legend()
        
def plot_alg_differences(ax, model1, model2, fwd_fn1, fwd_fn2, eval_data, key, colors=['g', 'b', 'c', 'r'], metrics=['loss', 'entr'], act='Softmax', corr_vs_incorr=True):
    metric_names = {'loss': 'Loss', 'p_corr': 'P correct token', 'entr': 'Entropy'}
    out1 = eval_step(model=model1,
                     fwd_fn=fwd_fn1, 
                     loss_fn=ce, 
                     x=eval_data['examples'],
                     y=eval_data['labels'], 
                     key=key, 
                     classification=True)
    out2 = eval_step(model=model2,
                     fwd_fn=fwd_fn2, 
                     loss_fn=ce, 
                     x=eval_data['examples'],
                     y=eval_data['labels'], 
                     key=key, 
                     classification=True)

    if corr_vs_incorr:
        masks = dict()
        
        for val1 in [True, False]:
            for val2 in [True, False]:
                masks['TR: {}, GD: {}'.format('Correct' if val1 else 'Incorrect', 'Correct' if val2 else 'Incorrect')] = jnp.logical_and(out1['accs'] == val1, 
                                                                                    out2['accs'] == val2)
        for j, metric in enumerate(metrics):
            for i, label in enumerate(masks):
                ax[j].scatter(out1[metric][masks[label]], out2[metric][masks[label]], marker='.', label=label, color=colors[i], s=80)
                ax[j].axvline(jnp.mean(out1[metric]), c='gray', ls='--')
                ax[j].axhline(jnp.mean(out2[metric]), c='gray', ls='--')
                ax[j].set_title(metric_names[metric])
                ax[j].plot([jnp.min(out1[metric]), jnp.max(out1[metric])], [jnp.min(out1[metric]), jnp.max(out1[metric])], c='k', scalex=False, scaley=False, ls='--')
    
                ax[j].set_xlabel(f'{act} SA')
                ax[j].set_ylabel('GD')
    
                ax[j].set_box_aspect(1.0)
    
        handles, labels = ax[-1].get_legend_handles_labels()
        ax[-1].legend(handles, labels, scatterpoints=1, markerscale=2, bbox_to_anchor=(1,1))
    else:
        for j, metric in enumerate(metrics):
            ax[j].scatter(out1[metric], out2[metric], marker='.', s=80)
            ax[j].set_xlabel(f'{act} SA')
            ax[j].set_ylabel('GD')
            ax[j].set_title(metric_names[metric])
            ax[j].set_box_aspect(1.0)
            ax[j].axvline(jnp.mean(out1[metric]), c='gray', ls='--')
            ax[j].axhline(jnp.mean(out2[metric]), c='gray', ls='--')
            ax[j].plot([jnp.min(out1[metric]), jnp.max(out1[metric])], [jnp.min(out1[metric]), jnp.max(out1[metric])], c='k', scalex=False, scaley=False, ls='--')
    plt.show()

    
    def r2(y, y_pred):
        """
        Compute coefficient of determination (R^2).
    
        Args:
            y: jnp.ndarray, true values
            y_pred: jnp.ndarray, predicted values
    
        Returns:
            Scalar R^2 score
        """
        ss_res = jnp.sum((y - y_pred) ** 2)
        ss_tot = jnp.sum((y - jnp.mean(y)) ** 2)
        return 1 - ss_res / ss_tot
    
    return {k: jnp.sum(v) for k, v in masks.items()} if corr_vs_incorr else {metric: r2(out1[metric], out2[metric]) for metric in metrics}

def plot_analysis(ax, dots=[], pred_norms=[], norms=[], factor=1):
    n=len(pred_norms)
    ax.plot(jnp.linspace(0,(n-1)*factor, n), pred_norms, label="Preds diff", color="brown")
    if len(norms)==n:
        ax.plot(jnp.linspace(0,(n-1)*factor, n), norms, label="Model diff", color="orange")
    ax.set_xlabel("Training steps")
    ax.set_ylabel("L2 Norm", color="black")
    ax.tick_params(axis="y", labelcolor="black")
    ax.legend(loc="upper left", bbox_to_anchor=(0.1, 0.95))

    if len(dots)==n:
        ax2 = ax.twinx()
        ax2.plot(jnp.linspace(0,(n-1)*factor, n), dots, label="Cos sim", color="green")
        ax2.set_ylabel("Cosine sim", color="black")
        ax2.tick_params(axis="y", labelcolor="black")
        ax2.legend(loc="upper right", bbox_to_anchor=(0.95, 0.5))
    ax.set_box_aspect(0.8)
    
def mean_sum_exp(beta, n_lab, c_len, n_samples, X_dim, data=None):
    if data is None:
        eval_sampler = jax.jit(samplers.make_balanced_classification_queries_sampler(n_lab, c_len, n_samples, X_dim))
        key = jax.random.PRNGKey(19)
        smpls = eval_sampler(key)
    else: smpls = data
    X = smpls['examples']
    x_q = X[:,-1]
    sum_exp = jax.vmap(lambda x, xq: jnp.sum(jnp.exp(1/beta * (jnp.einsum('nd, d -> n', x[:-1], xq)-1))))(X, x_q)
    return {'mean': jnp.mean(sum_exp), 'std': jnp.std(sum_exp)}

def c_to_tmplr(c_sigma, c_eta, n_lab, cont_len, n_samples, X_dim):
    # returns tmp, lr
    tmp = jnp.sqrt(n_lab+X_dim)/c_sigma
    lr = c_eta*cont_len / mean_sum_exp(tmp, n_lab, cont_len, n_samples, X_dim)['mean']
    return tmp, lr

def tmplr_to_c(tmp, lr, n_lab, cont_len, n_samples, X_dim):
    #returns c_sigma, c_eta
    return jnp.sqrt(n_lab+X_dim)/tmp, lr*mean_sum_exp(tmp, n_lab, cont_len, n_samples, X_dim)['mean'] / cont_len

# this returns mean c_sigma and c_eta 
def get_constants(run, base_folder, i=-1):
    run_dir = base_folder + '/' + run
    model = get_model(run, base_folder, i)['model']
    
    qkv = model.transformer.blocks[0].attn.qkv.weight
    p = model.transformer.blocks[0].attn.proj.weight
    dim = model.transformer.blocks[0].attn.head_dim * model.transformer.blocks[0].attn.num_heads
    q, k, v = jnp.reshape(qkv, (3, -1, dim))
    qk = q.transpose() @ k
    pv = p @ v
    
    num_classes = model.num_classes
    submatrix = pv[-num_classes:, -num_classes:]
    c_eta = jnp.diag(submatrix) - (jnp.sum(submatrix, axis=0)-jnp.diag(submatrix))/(num_classes-1)

    c_sigma = jnp.diag(qk[:-num_classes, :-num_classes])
    
    return {'c_sigma': jnp.mean(c_sigma), 'c_eta':jnp.mean(c_eta)}

def get_tmp_lr(run, base_folder, i=-1):
    _, _, opts = get_run_defaults(f'{base_folder}/{run}')
    res = get_constants(run, i)
    tmp, lr = c_to_tmplr(res['c_sigma'], res['c_eta'], opts.n_labels, opts.eval_context_len, 500, opts.X_dim)
    return {'tmp': tmp, 'lr':lr}