import pickle
import torch
import numpy as np
import matplotlib.pyplot as plt

# images path
cifar_dir = "Datasets/cifar-10-batches-py/"

# number of nurons in the hidden layer
m = 50
# class number
K = 10
seed = 42


def loadBatch(filename):
    with open(cifar_dir + filename, "rb") as fo:
        batch = pickle.load(fo, encoding="bytes")

    X = batch[b"data"].T.astype(np.float64)
    y = np.array(batch[b"labels"])

    n = X.shape[1]
    Y = np.zeros((K, n), dtype=np.float64)
    Y[y, np.arange(n)] = 1

    return X, Y, y


X_train, Y_train, y_train = loadBatch("data_batch_1")
X_val, Y_val, y_val = loadBatch("data_batch_2")
X_test, Y_test, y_test = loadBatch("test_batch")


def normalizeData(X_train, X_val, X_test):
    mean_X = np.mean(X_train, axis=1).reshape(-1, 1)
    std_X = np.std(X_train, axis=1).reshape(-1, 1)

    X_train = (X_train - mean_X) / std_X
    X_val = (X_val - mean_X) / std_X
    X_test = (X_test - mean_X) / std_X
    return X_train, X_val, X_test, mean_X, std_X


X_train, X_val, X_test, mean_X, std_X = normalizeData(X_train, X_val, X_test)


net_params = {}
net_params["W"] = [None] * 2
net_params["b"] = [None] * 2


def initializeData(net_params, D, m, K):
    L = len(net_params["W"])  # Assuming L is the number of layers
    for l in range(L):
        if l == 0:
            net_params["W"][l] = np.random.randn(m, D) / np.sqrt(D)
            net_params["b"][l] = np.zeros((m, 1))
        elif l == L - 1:
            net_params["W"][l] = np.random.randn(K, m) / np.sqrt(m)
            net_params["b"][l] = np.zeros((K, 1))
        else:
            net_params["W"][l] = np.random.randn(m, m) / np.sqrt(m)
            net_params["b"][l] = np.zeros((m, 1))

    return net_params

net_params = initializeData(net_params, X_train.shape[0], m, K)


# Exercise 1.4
def softmax(s):
    e = np.exp(s - np.max(s, axis=0))
    return e / np.sum(e, axis=0)


# same as assignment 1
def computeLoss(P, y):
    n = P.shape[1]
    probes_n = P[y, np.arange(n)]  

    L = -np.sum(np.log(probes_n)) / n
    return L

# same as assignment 1
def computeAccuracy(P, y):
    predicted = np.argmax(P, axis=0) 
    acc = np.mean(predicted == y)
    return acc


def applyNetwork(X, network, dropout_rate=0, training=True):
    W = network["W"]
    b = network["b"]
    s1 = W[0] @ X + b[0]
    h = np.maximum(0, s1)  # ReLU activation
    mask = None
    if training and dropout_rate > 0:
            mask = (np.random.rand(*h.shape) > dropout_rate).astype(float)
            h *= mask / (1 - dropout_rate)  # Inverted dropout scaling  
    s2 = W[1] @ h + b[1]
    P = softmax(s2)
    fp_data = {"s1": s1, "h": h, "P": P, "mask": mask}
    return fp_data


fp_data = applyNetwork(X_train[:, :100], net_params)


def backwardPass(X, Y, fp_data, network, lam,dropout_rate=0):
    W = network["W"]
    s1 = fp_data["s1"]
    h = fp_data["h"]
    P = fp_data["P"]
    mask = fp_data["mask"]

    n = X.shape[1]

    # last layer gradients
    G2 = P - Y
    # hidden layer gradients
    G1 = W[1].T @ G2
    G1[s1 <= 0] = 0  # ReLU backpropagation

    if mask is not None:
        G1 *= mask / (1 - dropout_rate)  # Apply dropout mask to gradients

    dW2 = G2 @ h.T / n + 2 * lam * W[1]
    db2 = np.sum(G2, axis=1, keepdims=True) / n

    dW1 = G1 @ X.T / n + 2 * lam * W[0]
    db1 = np.sum(G1, axis=1, keepdims=True) / n
    # Store gradients in a dictionary for 2 layers
    grads = {"dW": [dW1, dW2], "db": [db1, db2]}
    return grads



import torch

def ComputeGradsWithTorch(X, y, network_params, lam):
    
    Xt = torch.from_numpy(X)

    L = len(network_params['W'])

    # will be computing the gradient w.r.t. these parameters    
    W = [None] * L
    b = [None] * L    
    for i in range(len(network_params['W'])):
        W[i] = torch.tensor(network_params['W'][i], requires_grad=True)
        b[i] = torch.tensor(network_params['b'][i], requires_grad=True)        

    ## give informative names to these torch classes        
    apply_relu = torch.nn.ReLU()
    H = apply_relu(W[0] @ Xt + b[0])
    scores = W[1] @ H + b[1]
    apply_softmax = torch.nn.Softmax(dim=0)

    #### BEGIN your code ###########################
    
    # Apply the scoring function corresponding to equations (1-3) in assignment description 
    # If X is d x n then the final scores torch array should have size 10 x n 

    #### END of your code ###########################            

    # apply SoftMax to each column of scores     
    P = apply_softmax(scores)
    
    # compute the loss
    n = X.shape[1]
    loss = torch.mean(-torch.log(P[y, np.arange(n)]))
    
    if lam > 0:
         cost = loss + lam * (torch.sum(W[0]**2) + torch.sum(W[1]**2))
         cost.backward()
    else:
         loss.backward()

    # extract the computed gradients and make them numpy arrays 
    grads = {}
    grads['W'] = [None] * L
    grads['b'] = [None] * L
    for i in range(L):
        grads['W'][i] = W[i].grad.numpy()
        grads['b'][i] = b[i].grad.numpy()

    return grads

def computeRelativeError(ga, gn, eps=1e-10):
    return np.max(np.abs(ga - gn) / np.maximum(eps, np.abs(ga) + np.abs(gn)))

d_small = 5
n_small = 3
m = 6
lam = 0

small_net = {'W': [None]*2, 'b': [None]*2}
rng = np.random.default_rng(seed)

small_net['W'][0] = (1/np.sqrt(d_small))*rng.standard_normal(size = (m, d_small))
small_net['b'][0] = np.zeros((m, 1))
small_net['W'][1] = (1/np.sqrt(m))*rng.standard_normal(size = (10, m))
small_net['b'][1] = np.zeros((10, 1))
X_small = X_train[0:d_small, 0:n_small]
Y_small = Y_train[:, 0:n_small]
y_small = y_train[0:n_small] 
fp_data = applyNetwork(X_small, small_net)
my_grads = backwardPass(X_small, Y_small, fp_data, small_net, lam)
torch_grads = ComputeGradsWithTorch(X_small, y_small, small_net, lam)

for l in range(len(small_net['W'])):
    print(f"Relative error for W[{l}]: {computeRelativeError(my_grads['dW'][l], torch_grads['W'][l])}")
    print(f"Relative error for b[{l}]: {computeRelativeError(my_grads['db'][l], torch_grads['b'][l])}") 

lam = 0.1
my_grads_reg    = backwardPass(X_small, Y_small, fp_data, small_net,lam)
torch_grads_reg = ComputeGradsWithTorch(X_small, y_small, small_net, lam)

for l in range(len(small_net['W'])):
    print(f"Relative error with regularization for W[{l}]: {computeRelativeError(my_grads_reg['dW'][l], torch_grads_reg['W'][l])}")
    print(f"Relative error with regularization for b[{l}]: {computeRelativeError(my_grads_reg['db'][l], torch_grads_reg['b'][l])}")


# exercise 3 start here
eta_min =0.00001
eta_max = .1
n_s = 500
n_batch = 100
n_epochs = 1000
lam = 0.1

def cyclicLearningRate(t, eta_min, eta_max, n_s):
    l = t // (2 * n_s)
    if 2*l*n_s <= t <= (2*l+1)*n_s:
        eta = eta_min + ((t - 2 * l * n_s) / n_s) * (eta_max - eta_min)
    else:
       eta = eta_max - ((t - (2 * l + 1) * n_s) / n_s) * (eta_max - eta_min)
    return eta

# check key points
print(cyclicLearningRate(0, eta_min, eta_max, n_s))      # should be eta_min
print(cyclicLearningRate(500, eta_min, eta_max, n_s))    # should be eta_max
print(cyclicLearningRate(1000, eta_min, eta_max, n_s))   # should be eta_min
print(cyclicLearningRate(1500, eta_min, eta_max, n_s))   # should be eta_max
print(cyclicLearningRate(2000, eta_min, eta_max, n_s))   # should be eta_min

import matplotlib.pyplot as plt
def translateImage(xx, tx, ty):
    xx_shifted = np.zeros_like(xx)
    
    aa = np.arange(32).reshape((32, 1))
    vv = np.tile(32*aa, (1, 32-abs(tx)))
    bb1 = np.arange(abs(tx), 32, 1).reshape((32-abs(tx), 1))
    bb2 = np.arange(0, 32-abs(tx), 1).reshape((32-abs(tx), 1))
    
    ind_fill = vv.reshape((32*(32-abs(tx)), 1)) + np.tile(bb1, (32, 1))
    ii = np.transpose(np.nonzero(ind_fill > abs(ty)*32+1))
    ind_fill = ind_fill[ii[0,0]:]
    
    ind_xx = vv.reshape((32*(32-abs(tx)), 1)) + np.tile(bb2, (32, 1))
    ii = np.transpose(np.nonzero(ind_xx < 1024-abs(ty)*32))
    ind_xx = ind_xx[0:ii[-1, 0]+1]

    # fix shape mismatch — trim to same length
    min_len = min(len(ind_fill), len(ind_xx))
    ind_fill = ind_fill[:min_len]
    ind_xx   = ind_xx[:min_len]
    
    inds_fill = np.vstack((ind_fill, 1024+ind_fill, 2048+ind_fill))
    inds_xx   = np.vstack((ind_xx,   1024+ind_xx,   2048+ind_xx))
    
    xx_shifted[inds_fill] = xx[inds_xx]
    return xx_shifted

# use given translateImage function to augment data with random translations
def randomTranslate(X_batch):
    X_out = X_batch.copy()
    n = X_batch.shape[1]
    for i in range(n):
        # only translate 50% of images
        if np.random.rand() < 0.5:  
            tx = np.random.randint(-3, 4)  
            ty = np.random.randint(-3, 4)  
            # skip
            if tx != 0 or ty != 0:      
                X_out[:, i] = translateImage(X_batch[:, i], tx, ty)
    return X_out


m=256
import copy
def miniBatchGD(X, Y, y, X_val, Y_val, y_val, net_params, eta_min, eta_max, n_s, n_cycles, 
                lam, n_batch,dropout_rate=0,augment=False):
    
    train_losses, val_losses = [], []
    train_costs,  val_costs  = [], []
    train_accs,   val_accs   = [], []
    update_steps             = []
    trained_net = copy.deepcopy(net_params)
    n= X.shape[1]
    total_steps = 2 * n_cycles * n_s
    print(f"Total steps: {total_steps} for {n_cycles} cycles and {n_s} steps per half cycle.")  
   # shuffle data at start
    idx = rng.permutation(n)
    X_shuf = X[:, idx]
    Y_shuf = Y[:, idx]
    y_shuf = y[idx]
    batch_pos = 0

    for t in range(total_steps):

        # reshuffle when we've used all data
        if batch_pos + n_batch > n:
            idx       = rng.permutation(n)
            X_shuf    = X[:, idx]
            Y_shuf    = Y[:, idx]
            y_shuf    = y[idx]
            batch_pos = 0

        # get mini-batch
        X_batch   = X_shuf[:, batch_pos:batch_pos + n_batch]
        Y_batch   = Y_shuf[:, batch_pos:batch_pos + n_batch]
        batch_pos += n_batch

        eta_t = cyclicLearningRate(t, eta_min, eta_max, n_s)
        if augment:
            X_batch = horizontalFlip(X_batch)
            X_batch = randomTranslate(X_batch)
        # X_batch = horizontalFlip(X_batch)
        fp_data    = applyNetwork(X_batch, trained_net, dropout_rate=dropout_rate, training=True)
        grads = backwardPass(X_batch, Y_batch, fp_data, trained_net, lam, dropout_rate=dropout_rate)

        for l in range(len(trained_net['W'])):
            trained_net['W'][l] -= eta_t * grads['dW'][l]
            trained_net['b'][l] -= eta_t * grads['db'][l]
        if t % 100 == 0:
            fp_train = applyNetwork(X, trained_net, dropout_rate=0, training=False)
            P_train  = fp_train['P']

            # training metrics
            t_loss   = computeLoss(P_train, y)
            t_cost   = t_loss + lam * (np.sum(trained_net['W'][0]**2) +
                                    np.sum(trained_net['W'][1]**2))
            t_acc    = computeAccuracy(P_train, y)

            # validation metrics
            fp_val  = applyNetwork(X_val, trained_net, dropout_rate=0, training=False)
            P_val   = fp_val['P']
            v_loss  = computeLoss(P_val, y_val)
            v_cost  = v_loss + lam * (np.sum(trained_net['W'][0]**2) +
                                    np.sum(trained_net['W'][1]**2))
            v_acc   = computeAccuracy(P_val, y_val)

            train_losses.append(t_loss);  val_losses.append(v_loss)
            train_costs.append(t_cost);   val_costs.append(v_cost)
            train_accs.append(t_acc);     val_accs.append(v_acc)
            update_steps.append(t)

            print(f't={t:5d} | eta={eta_t:.5f} | '
                f'train cost={t_cost:.3f} acc={t_acc:.3f} | '
                f'val cost={v_cost:.3f} acc={v_acc:.3f}')

    # return trained_net
    return (trained_net, train_losses, val_losses,
            train_costs, val_costs, train_accs, val_accs, update_steps)

d = X_train.shape[0]
net_params = initializeData({'W': [None]*2, 'b': [None]*2}, d, m, K)

def plotCurves(train_losses, val_losses, train_costs, val_costs,
               train_accs, val_accs, update_steps, title=''):

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(title)

    # cost plot
    axs[0].plot(update_steps, train_costs, label='training')
    axs[0].plot(update_steps, val_costs,   label='validation', color='red')
    axs[0].set_xlabel('update step')
    axs[0].set_ylabel('cost')
    axs[0].set_title('Cost plot')
    axs[0].legend()

    # loss plot
    axs[1].plot(update_steps, train_losses, label='training')
    axs[1].plot(update_steps, val_losses,   label='validation', color='red')
    axs[1].set_xlabel('update step')
    axs[1].set_ylabel('loss')
    axs[1].set_title('Loss plot')
    axs[1].legend()

    # accuracy plot
    axs[2].plot(update_steps, train_accs, label='training')
    axs[2].plot(update_steps, val_accs,   label='validation', color='red')
    axs[2].set_xlabel('update step')
    axs[2].set_ylabel('accuracy')
    axs[2].set_title('Accuracy plot')
    axs[2].legend()

    plt.tight_layout()
    plt.savefig(f'curves_{title}.png', dpi=150, bbox_inches='tight')
    plt.show()


# data augmentation - horizontal flip
def horizontalFlip(X_batch):
    X_flipped = X_batch.copy()
    n = X_batch.shape[1]
    
    for i in range(n):
        # randomly flip 
        if np.random.rand() < 0.5:
            img = X_batch[:, i].reshape(3, 32, 32)  
            img = img[:, :, ::-1]                
            X_flipped[:, i] = img.reshape(3072)
    
    return X_flipped

X_all, Y_all, y_all = loadBatch('data_batch_1')
for i in range(2, 6):
    Xi, Yi, yi = loadBatch(f'data_batch_{i}')
    X_all = np.hstack([X_all, Xi])
    Y_all = np.hstack([Y_all, Yi])
    y_all = np.concatenate([y_all, yi])

X_all, _, _, mean_all, std_all = normalizeData(X_all, X_all, X_all)

# last 5000 samples for validation, rest for training
X_train_all = X_all[:, :-5000]
Y_train_all = Y_all[:, :-5000]
y_train_all = y_all[:-5000]

X_val_all   = X_all[:, -5000:]
Y_val_all   = Y_all[:, -5000:]
y_val_all   = y_all[-5000:]


X_train, X_val, X_test, mean_X, std_X = normalizeData(X_train, X_val, X_test)

# search for best lambda
# print(f'\nlambda search with augmentation and m={m}')
n_train = X_train_all.shape[1]
n_batch = 100
n_s_search = int(2 * np.floor(n_train / n_batch))
n_cycles_search = 5

# # 8 values uniformly on log scale from 1e-5 to 1e-1
# l_min, l_max = -5, -1
# lam_values = [10**(l_min + (l_max - l_min) * i / 7) for i in range(8)]

# search_results = []

# for lam in lam_values:
#     print(f'\nlam={lam:.2e}')
#     net = initializeData({'W': [None]*2, 'b': [None]*2}, d, m, K)
    
#     trained, *_, val_accs, update_steps = miniBatchGD(
#         X_train_all, Y_train_all, y_train_all,
#         X_val_all,   Y_val_all,   y_val_all,
#         net, 1e-5, 1e-1, n_s_search, n_cycles_search, lam, n_batch, dropout_rate=0, augment=True)

#     best_val_acc = max(val_accs)
#     search_results.append((lam, best_val_acc))
#     print(f'lam={lam:.2e}  best val acc={best_val_acc:.4f}')

# print('\nSearch results sorted by validation accuracy with augmentation:')
# for lam, acc in sorted(search_results, key=lambda x: -x[1]):
#     print(f'lam={lam:.2e}  val acc={acc:.4f}')


#fine search
# l_min_fine, l_max_fine = -5, -3
# lam_values_fine = [10**(l_min_fine + (l_max_fine - l_min_fine) * i / 7) for i in range(8)]

# fine_results = []

# for lam in lam_values_fine:
#     print(f'\nlam={lam:.2e} fine search')
#     net = initializeData({'W': [None]*2, 'b': [None]*2}, d, m, K)

#     trained, *_, val_accs, update_steps = miniBatchGD(
#         X_train_all, Y_train_all, y_train_all,
#         X_val_all,   Y_val_all,   y_val_all,
#         net, 1e-5, 1e-1, n_s_search, n_cycles_search, lam, n_batch,dropout_rate=0, augment=True)

#     best_val_acc = max(val_accs)
#     fine_results.append((lam, best_val_acc))
#     print(f'lam={lam:.2e}  best val acc={best_val_acc:.4f}')

# print('\nnarrow search results:')
# for lam, acc in sorted(fine_results, key=lambda x: -x[1]):
#     print(f'lam={lam:.2e}  val acc={acc:.4f}')


# use best lam from fine search
#best_lam = 5.18e-4
best_lam = 1.93e-5

# split — only 1000 for validation this time
X_final_train = X_all[:, :-1000]
Y_final_train = Y_all[:, :-1000]
y_final_train = y_all[:-1000]

X_final_val   = X_all[:, -1000:]
Y_final_val   = Y_all[:, -1000:]
y_final_val   = y_all[-1000:]

n_final = X_final_train.shape[1]
n_s_final = int(2 * np.floor(n_final / n_batch))

print(f'Train: {n_final}  Val: {X_final_val.shape[1]}')
print(f'n_s: {n_s_final}')

net_final = initializeData({'W': [None]*2, 'b': [None]*2}, d, m, K)

trained_final, train_losses_f, val_losses_f, train_costs_f, val_costs_f, \
train_accs_f, val_accs_f, update_steps_f = miniBatchGD(
    X_final_train, Y_final_train, y_final_train,
    X_final_val,   Y_final_val,   y_final_val,
    net_final, 1e-5, 1e-1, n_s_final, 5, best_lam, n_batch,dropout_rate=0,augment=True)

# plot
plotCurves(train_losses_f, val_losses_f, train_costs_f, val_costs_f,
           train_accs_f, val_accs_f, update_steps_f,
           title='bonus2_m256_aug_5cycles')

# test accuracy
fp_test  = applyNetwork(X_test, trained_final, dropout_rate=0, training=False)
P_test   = fp_test['P']
test_acc = computeAccuracy(P_test, y_test)
# print(f'\nFinal test accuracy m=256 with augmentation: {test_acc:.4f}')
print(f'\nBonus 2 test accuracy: {test_acc:.4f}')



# img_orig = X_train[:, 0].reshape(3, 32, 32).transpose(1, 2, 0)
# img_flip = horizontalFlip(X_train[:, 0:1])[:, 0].reshape(3, 32, 32).transpose(1, 2, 0)

# fig, axs = plt.subplots(1, 2)
# axs[0].imshow((img_orig - img_orig.min()) / (img_orig.max() - img_orig.min()))
# axs[0].set_title('Original')
# axs[1].imshow((img_flip - img_flip.min()) / (img_flip.max() - img_flip.min()))
# axs[1].set_title('Flipped')
# plt.show()




# img_orig = X_train[:, 0]
# img_trans = translateImage(img_orig, tx=3, ty=2)

# fig, axs = plt.subplots(1, 2)
# axs[0].imshow(img_orig.reshape(3,32,32).transpose(1,2,0))
# axs[0].set_title('Original')
# axs[1].imshow(img_trans.reshape(3,32,32).transpose(1,2,0))
# axs[1].set_title('Translated tx=3, ty=2')
# plt.show()

