#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 31 15:03:42 2024

@author: dubreuil
"""


import sys
sys.path.append('../../')
#import torch
from methodsRNN import input_dependent_transitions as idt
from methodsRNN.modules import *

lambda_vec = np.array([0])
support_size = 41
nb_states = 4#,100])

gamma_vec = np.array([0.5,1])

nb_epochs = 50
nb_examples = 1


exct = True
idt.min_state_duration = 1000
idt.average_state_duration = 1500
idt.max_state_duration = 2000
idt.decision_duration = 800
idt.stimulus_duration = 200
idt.setup()
inh_release = True
noise_std = 5e-2
alpha = 0.2
lr_base = 1e-2


for j in range(nb_examples):
    for m in range(len(gamma_vec)):
        for n in range(len(lambda_vec)):
            memory_layer_size = nb_states*support_size
            gate_layer_size = int(gamma_vec[m]*memory_layer_size)
            N = memory_layer_size + gate_layer_size
            lambda_reg = lambda_vec[n]
            
            x_train, y_train, mask_train = x_train, y_train, mask_train = idt.train_dictionnary_data(1, nb_states, fraction_validation_trials=0., std=0,\
input_strength = 10, fraction_catch_trials=0.,extinction = exct,sharp=True)

            # set the read-out vectors that will stay fix throughout training 
 
            name_load = 'train_dictionary_sharp_ssize41_nbstates'+str(nb_states)+'_v'+str(j)
            net = FullRankRNN(nb_states, memory_layer_size, nb_states, noise_std, alpha, nl='relu')
            net.load_state_dict(torch.load("../../models/Fig1/"+name_load+".pt", map_location='cpu'))
            output = net(x_train)
            print(net.wrec.shape)
            #stop
            wi0 = net.wi_full
            wo0 = net.wo_full
            wrec0 = net.wrec
            
            input_gate_size = 1
            wig0 = 5*torch.ones((input_gate_size,gate_layer_size))
  
            name_save = 'train_svoboda_ec_nbstates_10000lambda'+str(int(10000*lambda_reg))+'_100gamma'+str(int(100*gamma_vec[m]))+'_v'+str(j)            
 
            wCT0 = -0.025/np.sqrt(gate_layer_size) + torch.randn(memory_layer_size,gate_layer_size)/np.sqrt(gate_layer_size)
            wTC0 = -0.1/np.sqrt(nb_states*support_size) + torch.randn(gate_layer_size,memory_layer_size)/np.sqrt(nb_states*support_size)
 
            
            net = TrainGatesBisBis(nb_states,input_gate_size, memory_layer_size, gate_layer_size, nb_states, noise_std, alpha,\
                                        train_wi=False,train_wi_gate = False, train_wo=False,rho=0.8,wrec_init = wrec0,wTC_init = wTC0, wCT_init = wCT0,  \
                                      wi_init = wi0, wo_init = wo0, wi_gate_init=wig0, nl='relu', tau_gates = 0.2)
 
                
            x_train, y_train, mask_train = idt.generate_transition_svoboda_4states_data(1000, fraction_validation_trials=0., std=0,\
    inhibition_release = inh_release, input_strength = 10, fraction_catch_trials=0.,extinction = True,sharp=True)


        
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
            
            
 
                     
                     
                    
                    
                    
                    