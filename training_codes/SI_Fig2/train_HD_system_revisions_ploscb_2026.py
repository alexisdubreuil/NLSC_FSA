#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 10:40:18 2026

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 12:42:52 2025

@author: dubreuil
"""


import sys
sys.path.append('../')
#import torch
from low_rank_rnns import input_dependent_transitions as idt
from low_rank_rnns.modules import *


"""
Training NLSC on the Head-direction task:
    - Load dictionary network
    - Initialize NLSC
    - Generate input-output data set
    - Train and save network
"""

support_size = 41 # number of dictionary neurons per dictionary state
nb_states_vec = np.array([20]) # number of dictionary states
gamma_vec = np.array([1]) # ratio between dictionary and gate neurons

nb_epochs = 50 # nb of training epochs
nb_examples = 10 # nb of trained ANN per condition

# parametrize trial epochs durations
exct = True
idt.min_state_duration = 1000
idt.average_state_duration = 1500
idt.max_state_duration = 2000
idt.decision_duration = 800
idt.stimulus_duration = 200
idt.setup()

noise_std = 5e-2 # magnitude of independent noises to neurons
alpha = 0.2 # discretization time step

for j in range(nb_examples):
    for k in range(len(nb_states_vec)):
        for m in range(len(gamma_vec)):
            
            nb_states = int(nb_states_vec[k])
            memory_layer_size = nb_states*support_size
            gate_layer_size = int(gamma_vec[m]*memory_layer_size)
            N = memory_layer_size + gate_layer_size
            
            # Load dictionary obtained with training_ANNs/train_dictionaries.py
            x_train, y_train, mask_train = idt.train_dictionnary_data(1, nb_states, fraction_validation_trials=0., std=0,\
            input_strength = 10, fraction_catch_trials=0.,extinction = exct,sharp=True)
            name_load = 'train_dictionary_sharp_ssize41_nbstates'+str(nb_states)+'_v'+str(j%2)
            net = FullRankRNN(nb_states, memory_layer_size, nb_states, noise_std, alpha, nl='relu')
            #net.load_state_dict(torch.load("../../models/Fig2/"+name_load+".pt", map_location='cpu'))
            net.load_state_dict(torch.load("../models/"+name_load+".pt", map_location='cpu'))
            output = net(x_train)
            print(net.wrec.shape)
            
            # define initial values for
            wi0 = net.wi_full # dictionary input vector W_{in}^{init}
            wo0 = net.wo_full # output vector W_{out}
            wrec0 = net.wrec # recurrent matrix of the dictionary W_{rec}^{dic}
            
            # initialize W_{in}^{Go} for clockwise and counter-clockwise velocity inputs
            input_gate_size = 2
            wig0 = torch.zeros((input_gate_size,gate_layer_size))
            wig0[0,:] = 0.001*torch.rand((gate_layer_size,))
            wig0[1,:] = 0.001*torch.rand((gate_layer_size,))
            
            # initialize W^{gd} and W^{dg}
            wCT0 = -0.025/np.sqrt(gate_layer_size) + torch.randn(memory_layer_size,gate_layer_size)/np.sqrt(gate_layer_size)
            wTC0 = -0.05/np.sqrt(20*support_size) + torch.randn(gate_layer_size,memory_layer_size)/np.sqrt(20*support_size)
            
            # define network to be trained
            name_save = 'HD_system_20_states_revisions_v'+str(j+2)
            net = TrainGatesBisBis(nb_states,input_gate_size, memory_layer_size, gate_layer_size, nb_states, noise_std, alpha,\
                train_wi=False, train_wi_gate = True, train_wo=False,train_wTC=False, rho=0.8, wrec_init = wrec0, wTC_init = wTC0, wCT_init = wCT0,  \
              wi_init = wi0, wo_init = wo0, wi_gate_init=wig0, nl='relu', tau_gates = .2)
            
            
            # generate input/output data sets (pairs of succesive angular positions)
            x_train, y_train, mask_train = idt.train_multiple_transitions_2clocks_data(1000, nb_states, nb_states, fraction_validation_trials=0., std=0,\
                                                                                           input_strength = 1000, fraction_catch_trials=0.,extinction = exct,sharp=True)
            
            
             # train network
            train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=False, cuda=True, clip_gradient=.1,lambda3=0)
            
            torch.save(net.state_dict(),'../models/'+name_save+'.pt'.format(memory_layer_size+gate_layer_size))
            
            
                        
