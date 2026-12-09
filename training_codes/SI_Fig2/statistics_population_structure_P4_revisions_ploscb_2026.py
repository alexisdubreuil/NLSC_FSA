#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 12:39:23 2026

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 13:08:43 2025

@author: dubreuil
"""


import sys
sys.path.append('../')
#import torch
from low_rank_rnns import input_dependent_transitions as idt
from low_rank_rnns.modules import *
import math

lambda_vec = np.array([0])


support_size = 41
nb_states_vec = np.array([4])#,100])

gamma_vec = np.array([10])
alpha_T_vec = np.array([1])

nb_epochs_bl = 250
nb_examples = 10


exct = True
idt.min_state_duration = 1000
idt.average_state_duration = 1500
idt.max_state_duration = 2000
idt.decision_duration = 800
idt.setup()

noise_std = 5e-2
alpha = 0.2
lr_base = 1e-2


for j in range(nb_examples):
    for k in range(len(nb_states_vec)):
        for l in range(len(alpha_T_vec)):
            for m in range(len(gamma_vec)):
                for n in range(len(lambda_vec)):
                    print(j,k,l,m,n)
                    nb_states = int(nb_states_vec[k])
                    memory_layer_size = nb_states*support_size
                    gate_layer_size = int(gamma_vec[m]*memory_layer_size)
                    N = memory_layer_size + gate_layer_size
                    lambda_reg = lambda_vec[n]
                    nb_epochs = nb_epochs_bl
                    
                    x_train, y_train, mask_train = x_train, y_train, mask_train = idt.train_dictionnary_data(1, nb_states, fraction_validation_trials=0., std=0,\
     input_strength = 10, fraction_catch_trials=0.,extinction = exct,sharp=True)
                        
                    nb_contexts = math.factorial(nb_states)-1

                    # set the read-out vectors that will stay fix throughout training 

                    name_load = 'train_dictionary_sharp_ssize41_nbstates'+str(nb_states)+'_v'+str(j%2)
                    net = FullRankRNN(nb_states, memory_layer_size, nb_states, noise_std, alpha, nl='relu')
                    net.load_state_dict(torch.load("../models/"+name_load+".pt", map_location='cpu'))
                    output = net(x_train)
                    print(net.wrec.shape)
                    #stop
                    wi0 = net.wi_full
                    wo0 = net.wo_full
                    wrec0 = net.wrec

                    input_gate_size = nb_contexts
                    wig0 = 0.05*torch.randn((input_gate_size,gate_layer_size))

                    name_save = 'statistics_FSA_4states_all_permutations_revisions_v'+str(j)
                    wCT0 = 0.8*torch.randn(memory_layer_size,gate_layer_size)/gate_layer_size
                    #wTC0 = -0.15*torch.ones(gate_layer_size, memory_layer_size)
                    # wCT0 = -0.025/np.sqrt(gate_layer_size) + torch.randn(memory_layer_size,gate_layer_size)/np.sqrt(gate_layer_size)
                    wTC0 = -2.5/np.sqrt(20*support_size) + torch.randn(gate_layer_size,memory_layer_size)/np.sqrt(20*support_size)

                    net = TrainGatesBisBis(nb_states,input_gate_size, memory_layer_size, gate_layer_size, nb_states, noise_std, alpha,\
                                                train_wi=False,train_wi_gate = True, train_wo=False,rho=0.8,wrec_init = wrec0,wTC_init = wTC0, wCT_init = wCT0,  \
                                              wi_init = wi0, wo_init = wo0, wi_gate_init=wig0, nl='relu', tau_gates = 0.2)

                   # x_train, y_train, mask_train = idt.train_multiple_transitions_Kclocks_4statesperm_data(1000, nb_states, fraction_validation_trials=0., std=0,\
                 #input_strength = 1000, fraction_catch_trials=0.,extinction = exct,sharp=True,single=False,inhibition_release = False)


                 #    x_train, y_train, mask_train = idt.train_multiple_transitions_KclocksTrue_PA_data(1000, nb_states, fraction_validation_trials=0., std=0,\
                 # input_strength = 1000, fraction_catch_trials=0.,extinction = exct, sharp=True, single=False, inhibition_release = False)

                    x_train, y_train, mask_train = idt.train_multiple_transitions_Kclocks_corrected_data(1000, nb_states, fraction_validation_trials=0., std=0,\
                 input_strength = 1000, fraction_catch_trials=0.,extinction = exct, sharp=True, single=False, inhibition_release = False)

                    if lambda_reg == 0:
                        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                          clip_gradient=.1)
                    else:
                        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                          clip_gradient=.1,lambda7=lambda_reg)
                        
                    torch.save(net.state_dict(),'../models/'+name_save+'.pt'.format(memory_layer_size+gate_layer_size))
                    # torch.save((x_train.cpu(), y_train.cpu(), mask_train.cpu()), '../models/' + name_save + '_trainset.pt')
                    
                    
                    
                    # with torch.no_grad():
                    #     dev = next(net.parameters()).device
                    #     print('train-set loss:', loss_mse(net(x_train.to(dev)), y_train.to(dev), mask_train.to(dev)).item())
                    #     x_new, y_new, m_new = idt.train_multiple_transitions_KclocksTrue_PA_data(
                    #         1000, nb_states, fraction_validation_trials=0., std=0, input_strength=1000,
                    #         fraction_catch_trials=0., extinction=exct, sharp=True, single=False, inhibition_release=False)
                    #     print('fresh-data loss:', loss_mse(net(x_new.to(dev)), y_new.to(dev), m_new.to(dev)).item())
     
