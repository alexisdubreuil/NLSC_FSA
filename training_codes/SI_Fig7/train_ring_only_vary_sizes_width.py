#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct  1 10:13:51 2026

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 17 22:01:11 2026

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 16 21:25:48 2026

@author: dubreuil
"""

import sys
sys.path.append('../')

from low_rank_rnns import generate_bump_data as gbd
from low_rank_rnns.modules import *

nb_epochs = 250
nb_examples = 5

Ntot_vec = np.array([100,200,300])
ratios = np.array([0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3])
kappa_vec = np.array([1,2,4,8])

exct = True
gbd.min_state_duration = 1000
gbd.average_state_duration = 1500
gbd.max_state_duration = 2000
gbd.decision_duration = 800
gbd.setup()

alpha = 0.2
lr_base = 1e-2


def mexican_hat_connectivity(N, sigma_exp_ratio=0.25, sigma_inh_ratio=0.3, A_exp=1.0, A_inh=0.8):
    """
    Generate an N x N synaptic connectivity matrix with a Mexican hat profile.

    Parameters:
    - N: Size of the matrix (number of neurons).
    - sigma_exp_ratio: Width of the excitatory Gaussian as a fraction of N.
    - sigma_inh_ratio: Width of the inhibitory Gaussian as a fraction of N.
    - A_exp: Amplitude of the excitatory Gaussian.
    - A_inh: Amplitude of the inhibitory Gaussian.

    Returns:
    - W: N x N connectivity matrix with Mexican hat profile.
    """
    sigma_exp = sigma_exp_ratio * N
    sigma_inh = sigma_inh_ratio * N

    # Create a matrix of circular distances
    indices = np.arange(N)
    i, j = np.meshgrid(indices, indices, indexing='ij')
    d = np.minimum(np.abs(i - j), N - np.abs(i - j))  # Circular distance

    # Mexican hat profile: difference of two Gaussians
    W = A_exp * np.exp(-0.5 * (d / sigma_exp)**2) - A_inh * np.exp(-0.5 * (d / sigma_inh)**2)

    # Set diagonal to zero (no self-connections)
    np.fill_diagonal(W, 0)

    return W




for j in range(nb_examples):
    for z in range(len(Ntot_vec)):
        Ntot = Ntot_vec[z]
        noise_std = 1e-2*np.sqrt(Ntot)/np.sqrt(100)

        for i in range(len(ratios)):
            for k in range(len(kappa_vec)):
                r = ratios[i]
                gate_layer_size = int(round((2 * Ntot) / (r + 2) / 2)) * 2
                memory_layer_size = Ntot - gate_layer_size
                N = memory_layer_size
                kappa = kappa_vec[k]
                
                
                N = memory_layer_size
                x_train, y_train, mask_train = gbd.dictionary_bumps(1000, N, fraction_validation_trials=0., kappa=kappa, std=0,\
                fraction_catch_trials=0., extinction = True, sharp=True)
            
                # set the read-out vectors that will stay fix throughout training 
                wo0 = torch.eye(N)
                #w_rec0 = 2/N*torch.from_numpy(mexican_hat_connectivity(N))
                
                
                name_save = '2_train_dictionary_ring_random_N'+str(memory_layer_size)+'_width'+str(kappa)+'_v'+str(j)     
                # net = FullRankRNN(N, N, N, noise_std, alpha,\
                #                                        train_wi=False, train_wo=False,rho=0.8,\
                #                                      wi_init = 10*wo0.t(), wo_init = wo0,wrec_init=w_rec0,nl='relu') 
            
            
                net = FullRankRNN(N, N, N, noise_std, alpha,\
                                                       train_wi=False, train_wo=False,rho=0.8,\
                                                     wi_init = 10*wo0.t(), wo_init = wo0,nl='relu') 
            
                train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=False, cuda=True,
                         clip_gradient=.1)
                torch.save(net.state_dict(),'../models/'+name_save+'.pt'.format(N))
            
        
        
    
    
    
    
    



