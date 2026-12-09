#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 19 08:25:11 2025

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 10 15:14:05 2023

@author: dubreuil
"""

import sys
sys.path.append('../../')
#import torch
from methodsRNN import input_dependent_transitions as idt
from methodsRNN.modules import *

lambda_vec = np.array([0])


support_size = 41
nb_states_vec = np.array([20])
alpha_T_vec = np.array([1])
gamma_vec = np.array([0])

nb_epochs_bl = 75
nb_examples = 50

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
                    print('Yo,Yo')
                    print(j,k,l,m,n)
                    nb_states = int(nb_states_vec[k])
                    memory_layer_size = nb_states*support_size
                    gate_layer_size = int(gamma_vec[m]*memory_layer_size)
                    N = memory_layer_size + gate_layer_size
                    T = int(nb_states*alpha_T_vec[l])
                    lambda_reg = lambda_vec[n]
                    nb_epochs = nb_epochs_bl + 0*T
                    
                    x_train, y_train, mask_train = idt.train_dictionnary_data(1, nb_states, fraction_validation_trials=0., std=0,\
     input_strength = 10, fraction_catch_trials=0.,extinction = exct,sharp=True)

                    # set the read-out vectors that will stay fix throughout training 

                    name_load = 'train_dictionary_sharp_ssize41_nbstates'+str(nb_states)+'_v'+str(j%2)
                    net = FullRankRNN(nb_states, memory_layer_size, nb_states, noise_std, alpha, nl='relu')
                    net.load_state_dict(torch.load("../../models/SI_Fig1/"+name_load+".pt", map_location='cpu'))
                    output = net(x_train)
                    print(net.wrec.shape)
                    #stop
                    wi0 = net.wi_full
                    wo0 = net.wo_full
                    wrec0 = net.wrec
                    
                    wrec0_augmented = torch.zeros((memory_layer_size,memory_layer_size))
                    wrec0_augmented[0:memory_layer_size,0:memory_layer_size] = wrec0
                    # wrec0_augmented[0:memory_layer_size,memory_layer_size:] = -0.01075279 + 0.04011749*torch.randn(memory_layer_size,gate_layer_size)
                    # wrec0_augmented[memory_layer_size:,0:memory_layer_size:] = -0.01075279 + 0.04011749*torch.randn(gate_layer_size,memory_layer_size)
                    # wrec0_augmented[memory_layer_size:,memory_layer_size:] = -0.01075279 + 0.04011749*torch.randn(gate_layer_size,gate_layer_size)
                    
                    wi0_augmented = torch.zeros((nb_states+2,memory_layer_size))
                    wi0_augmented[0:nb_states,0:memory_layer_size] = wi0
                    clock_input = torch.randn((memory_layer_size,))
                    wi0_augmented[nb_states,:] = clock_input
                    clock_input = torch.randn((memory_layer_size,))
                    wi0_augmented[nb_states+1,:] = clock_input

                    wo0_augmented = torch.zeros((memory_layer_size,nb_states))
                    wo0_augmented[:,:] = wo0
                    
                    name_save = 'train_FullRank_2clocks_dic_feb2025_many_transitions_ssize41_nbstates'+str(nb_states)+'_10000lambda'+str(int(10000*lambda_reg))+'_100alphaT'+str(int(100*alpha_T_vec[l]))+'_100gamma'+str(int(100*gamma_vec[m]))+'_v'+str(j)            

                    net = FullRankRNN(nb_states+2,memory_layer_size, nb_states, noise_std, alpha,\
                                                train_wi=True, train_wo=False,rho=0.8,wrec_init=wrec0_augmented,\
                                              wi_init = wi0_augmented, wo_init = wo0_augmented, nl='relu')

                    x_train, y_train, mask_train = idt.train_multiple_transitions_Kclocks_PA_data(1000, nb_states, T, fraction_validation_trials=0., std=0,\
                 input_strength = 10, inhibition_release = False, fraction_catch_trials=0.,extinction = exct,sharp=True)

                    if lambda_reg == 0:
                        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                          clip_gradient=.1)
                    else:
                        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                          clip_gradient=.1,lambda7=lambda_reg)
                        
                    torch.save(net.state_dict(),'../../models/SI_Fig2/'+name_save+'.pt'.format(memory_layer_size))
