#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 10 14:55:32 2023

@author: dubreuil
"""

import sys
sys.path.append('../../')
#import torch
from methodsRNN import input_dependent_transitions as idt
from methodsRNN.modules import *

#lambda_vec = np.array([0,0.0005,0.001,0.01])
#lambda_vec = np.array([0,0.001,0.005,0.01])

lambda_vec = np.array([0,0.0005,0.001])
lambda_vec = np.array([0,0.01])


support_size = 41
nb_states_vec = np.array([20])#,100])

#nb_states_vec = np.array([20])#,100])

alpha_T_vec = np.array([1])
#gamma_vec = np.array([0.1,0.5,1])
gamma_vec = np.array([1,0.5,0.1,0.05,0.025,0.01])
gamma_vec = np.array([1])


#alpha_T_vec = np.array([1])
#gamma_vec = np.array([1])

nb_epochs_bl = 200
nb_examples = 1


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
                    nb_epochs = nb_epochs_bl
                    
                    x_train, y_train, mask_train = x_train, y_train, mask_train = idt.train_dictionnary_data(1, nb_states, fraction_validation_trials=0., std=0,\
     input_strength = 10, fraction_catch_trials=0.,extinction = exct,sharp=True)

                    # set the read-out vectors that will stay fix throughout training 

                    name_load = 'train_dictionary_sharp_ssize41_nbstates'+str(nb_states)+'_v'+str(j)
                    net = FullRankRNN(nb_states, memory_layer_size, nb_states, noise_std, alpha, nl='relu')
                    net.load_state_dict(torch.load("../../models/Fig1/"+name_load+".pt", map_location='cpu'))
                    output = net(x_train)
                    print(net.wrec.shape)
                    wi0 = net.wi_full
                    wo0 = net.wo_full
                    wrec0 = net.wrec
                    
                    wrec0_augmented = torch.zeros((memory_layer_size+gate_layer_size,memory_layer_size+gate_layer_size))
                    wrec0_augmented[0:memory_layer_size,0:memory_layer_size] = wrec0
                    wrec0_augmented[0:memory_layer_size,memory_layer_size:] = -0.01+ 0.04*torch.randn(memory_layer_size,gate_layer_size)
                    wrec0_augmented[memory_layer_size:,0:memory_layer_size:] = -0.01 + 0.04*torch.randn(gate_layer_size,memory_layer_size)
                    #wrec0_augmented[memory_layer_size:,0:memory_layer_size:] = -0.0001
                    wrec0_augmented[memory_layer_size:,memory_layer_size:] = -0.01 + 0.04*torch.randn(gate_layer_size,gate_layer_size)
                    
                    
                    wi0_augmented = torch.zeros((nb_states+1,memory_layer_size+gate_layer_size))
                    wi0_augmented[0:nb_states,0:memory_layer_size] = wi0
                    clock_input = torch.zeros((memory_layer_size+gate_layer_size,))
                    clock_input[memory_layer_size:memory_layer_size+gate_layer_size] = 1
                    wi0_augmented[nb_states,:] = clock_input
                    
                    #wi0_augmented[nb_states,:] = torch.randn((1,memory_layer_size+gate_layer_size))

                    wo0_augmented = torch.zeros((memory_layer_size+gate_layer_size,nb_states))
                    wo0_augmented[0:memory_layer_size,:] = wo0
                    
                    name_save = 'train_Jan24_FullRank_PA_scaledI_nonzeroWrecInit_October2023_many_transitions_ssize41_nbstates'+str(nb_states)+'_10000lambda'+str(int(10000*lambda_reg))+'_100alphaT'+str(int(100*alpha_T_vec[l]))+'_100gamma'+str(int(100*gamma_vec[m]))+'_v'+str(j)            
                    net = FullRankRNN(nb_states+1,memory_layer_size+gate_layer_size, nb_states, noise_std, alpha,\
                                                train_wi=True, train_wo=False,rho=0.8,wrec_init = wrec0_augmented,\
                                              wi_init = wi0_augmented, wo_init = wo0_augmented, nl='relu')


                    x_train, y_train, mask_train = idt.train_multiple_transitions_PA_data(1000, nb_states, T, fraction_validation_trials=0., std=0,\
                   input_strength = 1, fraction_catch_trials=0.,extinction = exct,sharp=True,mask_transition=True)


                    if lambda_reg == 0:
                        print('hi')
                        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                          clip_gradient=.1)
                        
                        # train(net_gauss, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                        #   clip_gradient=.1)
                         
                    else:
                        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                          clip_gradient=.1,lambda3=lambda_reg)
                        
                    torch.save(net.state_dict(),'../../models/Fig1/'+name_save+'.pt'.format(memory_layer_size+gate_layer_size))
                    
