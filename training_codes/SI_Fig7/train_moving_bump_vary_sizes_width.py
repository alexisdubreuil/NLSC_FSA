#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct  1 10:13:29 2026

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 17 21:51:59 2026

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 17 10:28:04 2026

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 13 18:07:08 2023

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 13 15:39:46 2023

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 10 15:14:05 2023

@author: dubreuil
"""

import sys
sys.path.append('../')

from low_rank_rnns import generate_bump_data as gbd
from low_rank_rnns.modules import *

import math


nb_epochs = 150

nb_examples = 5

Ntot_vec = np.array([100,200,300])
ratios = np.array([0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3])
kappa_vec = np.array([1,2,4,8])



exct = True
gbd.min_state_duration = 1000
gbd.average_state_duration = 1000
gbd.max_state_duration = 1000
gbd.decision_duration = 800
gbd.setup()

alpha = 0.2
lr_base = 1e-2



def inhibitory_feedforward_connectivity(memory_layer_size, gate_layer_size, sigma_ratio=0.3, A_inh=1.0):
    """
    Generate a feed-forward inhibitory connectivity matrix with maximum inhibition
    away from the center and near 0 inhibition near the center.

    Parameters:
    - memory_layer_size: Number of input neurons.
    - gate_layer_size: Number of output neurons.
    - sigma_ratio: Width of the Gaussian as a fraction of memory_layer_size.
    - A_inh: Amplitude of inhibition.

    Returns:
    - W: memory_layer_size x gate_layer_size connectivity matrix.
    """
    sigma = sigma_ratio * memory_layer_size

    # Map output neurons to positions in input space
    output_positions = np.arange(gate_layer_size) * (memory_layer_size / gate_layer_size)

    # Create matrices of input indices and output positions
    input_indices = np.arange(memory_layer_size)[:, np.newaxis]
    output_positions_mat = output_positions[np.newaxis, :]

    # Compute circular distances
    abs_diff = np.abs(input_indices - output_positions_mat)
    distances = np.minimum(abs_diff, memory_layer_size - abs_diff)

    # Compute inhibitory connectivity: near 0 at center, maximum away
    W = -A_inh * (1 - np.exp(-0.5 * (distances / sigma)**2))

    return torch.tensor(W, dtype=torch.float32)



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
        
            
                x_train, y_train, mask_train = gbd.dictionary_bumps(1, memory_layer_size, kappa=kappa, fraction_validation_trials=0., std=0,\
                fraction_catch_trials=0., extinction = True, sharp=True)
                name_load = '2_train_dictionary_ring_random_N'+str(memory_layer_size)+'_width'+str(kappa)+'_v'+str(j)  
                net = FullRankRNN(memory_layer_size, memory_layer_size, memory_layer_size, noise_std, alpha,nl='relu')
                net.load_state_dict(torch.load("../models/"+name_load+".pt", map_location='cpu'))
                output = net(x_train)
                print(net.wrec.shape)    
                
                x_train, y_train, mask_train = gbd.moving_dictionary_bump(1000, memory_layer_size, kappa=kappa, fraction_validation_trials=0,std=0)
            
                wi0 = net.wi_full
                wo0 = net.wo_full
                wrec0 = net.wrec
                
                input_gate_size = 2
                wig0 = torch.zeros(input_gate_size,gate_layer_size)
                wig0[0, :int(gate_layer_size/2)] = 1.0
                wig0[0, int(gate_layer_size/2):] = 0.0
                wig0[1, -int(gate_layer_size/2):] = 1.0
                wig0[1, :-int(gate_layer_size/2)] = 0.0
                
                wCT0 = 0.8*torch.randn(memory_layer_size,gate_layer_size)/gate_layer_size
                wTC0 = torch.zeros(gate_layer_size,memory_layer_size)
                v =  6/memory_layer_size*inhibitory_feedforward_connectivity( int(gate_layer_size/2), memory_layer_size, sigma_ratio=0.3, A_inh=1.0)
                # wTC0[0:int(gate_layer_size/2),:] = v
                # wTC0[int(gate_layer_size/2):,:] = v
                
                perm_indices = torch.stack([torch.randperm(memory_layer_size) for _ in range(int(gate_layer_size/2))])
                v_shuffled = v[torch.arange(int(gate_layer_size/2)).unsqueeze(1), perm_indices]
                wTC0[0:int(gate_layer_size/2),:] = v_shuffled
                
                perm_indices = torch.stack([torch.randperm(memory_layer_size) for _ in range(int(gate_layer_size/2))])
                v_shuffled = v[torch.arange(int(gate_layer_size/2)).unsqueeze(1), perm_indices]
                wTC0[int(gate_layer_size/2):,:] = v_shuffled
                
                #perm_indices = torch.stack([torch.randperm(memory_layer_size) for _ in range(gate_layer_size)])
            
                # Shuffle each row using the permutation indices
                #wTC0_prime = wTC0[torch.arange(gate_layer_size).unsqueeze(1), perm_indices]
                # tout le temps ils vont inhiber les gate les inputs: sauf pdt stim 2 où je vais avoir une input 
                
                name_save = '2_train_dictionary_moving_ring_shuffled_N'+str(Ntot)+'Ndic'+str(memory_layer_size)+'_kappa'+str(kappa)+'_v'+str(j)            
            
                net = TrainGatesBisBis(memory_layer_size, input_gate_size, memory_layer_size, gate_layer_size, memory_layer_size, noise_std, alpha,\
                                                            train_wrec=True,train_wi=False,train_wi_gate = False, train_wo=False,rho=0.8,wrec_init = wrec0,wTC_init = wTC0, wCT_init = wCT0,  \
                                                          wi_init = wi0, wo_init = wo0, wi_gate_init=wig0, nl='relu', tau_gates = 0.2)
            
                train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                                      clip_gradient=.1)
                
                torch.save(net.state_dict(),'../models/'+name_save+'.pt'.format(memory_layer_size+gate_layer_size))
