#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 26 11:10:09 2025

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 10 23:50:37 2024

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 10 14:55:32 2023

@author: dubreuil
"""

import sys
sys.path.append('../../')
#import torch
from methodsRNN import balistic_transitions as blt
from methodsRNN import input_dependent_transitions as idt

from methodsRNN.modules import *

support_size = 41
lambda_vec = np.array([0.01,0.05,0.1])
nb_states_vec = np.array([20])#,100])
state_duration_vec = np.array([100,250,500,750])
state_duration_vec = np.array([1000,1500])
state_duration_vec = np.array([250,500,750,1000])

gamma_vec = np.array([1])

nb_epochs_bl = 1000
nb_examples = 2

noise_std = 5e-2
alpha = 0.2
lr_base = 1e-2


for j in range(nb_examples):
    for k in range(len(nb_states_vec)):
        for n in range(len(lambda_vec)):
            for m in range(len(gamma_vec)):
                for l in range(len(state_duration_vec)):

                    print('Yo,Yo')
                    print(j,k,l,m,n)
                    nb_states = int(nb_states_vec[k])
                    memory_layer_size = nb_states*support_size
                    gate_layer_size = int(gamma_vec[m]*memory_layer_size)
                    N = memory_layer_size + gate_layer_size
                    lambda_reg = lambda_vec[n]
                    nb_epochs = nb_epochs_bl
                    
                    name_save = 'train_oscillatory_1seq_EC_state_duration'+str(state_duration_vec[l])+'nbstates'+str(nb_states)+'_10000lambda'+str(int(10000*lambda_reg))+'_100gamma'+str(int(100*gamma_vec[m]))+'_v'+str(j+1)            

                    if l==0:
                        x_train, y_train, mask_train = idt.train_multiple_transitions_PA_data(1, nb_states, nb_states, fraction_validation_trials=0., std=0,\
                  input_strength = 1, fraction_catch_trials=0., extinction = True, sharp=True, single=True, inhibition_release=True)
                        
                        name_load= 'trained_EC_go_cues_20states'
                        net = TrainGatesBisBis(nb_states,1, memory_layer_size, gate_layer_size, nb_states, noise_std, alpha, nl='relu', tau_gates = 0.2)
                        net.load_state_dict(torch.load("../../models/Fig6/"+name_load+".pt", map_location='cpu'))
                        output = net(x_train)
                        print(net.wrec.shape)
                        
                        wi0 = net.wi
                        wo0 = net.wo
                        wrec0 = net.wrec
                        wTC0 = net.wTC
                        wCT0 = net.wCT
                        
                        wi0_single = wi0[0,:].unsqueeze(0)
                        print(wi0_single.shape)

                        net = TrainGatesBisBis(1,0, memory_layer_size, gate_layer_size, nb_states, noise_std, alpha,\
                                                train_wi=True,train_wi_gate = False, train_wo=False,rho=0.8,wrec_init = wrec0,wTC_init = wTC0, wCT_init = wCT0,  \
                                              wi_init = wi0_single, wo_init = wo0, nl='relu', tau_gates = 0.2)

                    blt.state_duration = state_duration_vec[l]
                    blt.setup()
                    
                    x_train, y_train, mask_train = blt.balistic_1seq_data(100, nb_states, fraction_validation_trials=0., std=0,\
                   input_strength = 1, fraction_catch_trials=0.1,extinction = True,sharp=True,mask_transition=True)

                    if lambda_reg == 0:
                        print('hi')
                        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                          clip_gradient=.1)
                    else:
                        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=True, cuda=True,
                          clip_gradient=.1,lambda3=lambda_reg)
                        
                    torch.save(net.state_dict(),'../../models/Fig6/'+name_save+'.pt'.format(memory_layer_size+gate_layer_size))
                