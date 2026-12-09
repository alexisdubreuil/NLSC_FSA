#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep  6 14:27:41 2022

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Aug 30 16:05:39 2022

@author: dubreuil
"""

from math import floor
import random
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from methodsRNN.modules import loss_mse
from methodsRNN.helpers import map_device

# Task constants
deltaT = 20.


#fixation_duration = 100
#ctx_only_pre_duration = 100
#stimulus_duration = 800
#delay_duration = 300
#decision_duration = 100

fixation_duration = 100
stimulus_duration = 20
state_duration = 500


SCALE = 0.1
std_default = 1e-1  
# decision targets


def setup():
    """
    Call this function whenever changing one of the global task variables (modifies other global variables)
    """
    global fixation_duration_discrete, stimulus_duration_discrete, \
    average_state_duration_discrete,state_duration_discrete,\
    total_duration_1item, total_duration, total_duration2,total_duration4, stim1_begin, stim1_end
    
    fixation_duration_discrete = floor(fixation_duration / deltaT)
    stimulus_duration_discrete = floor(stimulus_duration / deltaT)
    state_duration_discrete = floor(state_duration /deltaT)

    stim1_begin = fixation_duration_discrete
    stim1_end = stim1_begin + stimulus_duration_discrete
    total_duration_1item = fixation_duration_discrete + 1*state_duration_discrete
    total_duration = fixation_duration_discrete + 3*state_duration_discrete
    total_duration2 = fixation_duration_discrete + 2*state_duration_discrete
    total_duration4 = fixation_duration_discrete + 4*state_duration_discrete
setup()

    
def balistic_1seq_data(num_trials, nb_states,fraction_catch_trials =0, fraction_validation_trials=0., std=std_default,\
         input_strength = 10, extinction=True, sharp=False, single=False, change_gocue = None, mask_transition=False):
    
    total_duration20 = fixation_duration_discrete + nb_states*state_duration_discrete
    if single:
        num_trials = nb_states
    
    nb_stim = 1
    nb_outputs = nb_states
    
    inputs = std * torch.randn((num_trials, total_duration20, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration20, nb_outputs), dtype=torch.float32)
    mask = torch.ones((num_trials, total_duration20, nb_outputs), dtype=torch.float32)
    
    stim_begin = fixation_duration_discrete
    stim_end = stim_begin + stimulus_duration_discrete
    #stim_end = np.zeros((nb_states,))
    response_begin = np.zeros((nb_states,),dtype=int)
    response_end = np.zeros((nb_states,),dtype=int)
    
    response_begin[0] = fixation_duration_discrete
    response_end[0] = response_begin[0]+ state_duration_discrete
    
    for i in range(nb_states-1):
        response_begin[i+1] = response_end[i]
        response_end[i+1] = response_begin[i+1] + state_duration_discrete

    for i in range(num_trials):
        
        if random.random() > fraction_catch_trials:
            inputs[i,stim_begin:stim_end,0] += 10 * SCALE
            for j in range(nb_states):
                targets[i, response_begin[j]:response_end[j],j] = 1
            
            

            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    
    
    
    
    
    
    
    
def balistic_2seq_data(num_trials, nb_states,fraction_catch_trials =0, fraction_validation_trials=0., std=std_default,\
         input_strength = 10, extinction=True, sharp=False, single=False, change_gocue = None, mask_transition=False):
    
    total_duration20 = fixation_duration_discrete + nb_states*state_duration_discrete
    if single:
        num_trials = nb_states
    
    nb_stim = 3
    nb_outputs = nb_states
    
    inputs = std * torch.randn((num_trials, total_duration20, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration20, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration20, nb_outputs), dtype=torch.float32)
    
    stim_begin = np.zeros((nb_states,),dtype=int)
    #stim_end = np.zeros((nb_states,))
    response_begin = np.zeros((nb_states,),dtype=int)
    response_end = np.zeros((nb_states,),dtype=int)
    
    response_begin[0] = fixation_duration_discrete
    response_end[0] = response_begin[0]+ state_duration_discrete
    
    for i in range(nb_states-1):
        response_begin[i+1] = response_end[i] + stimulus_duration_discrete
        response_end[i+1] = response_begin[i+1] + state_duration_discrete
        stim_begin[i+1] = response_end[i]
        
    stim_end = stim_begin + stimulus_duration_discrete

    
    for i in range(num_trials):
        
        if random.random() > (1-fraction_catch_trials):
            mask = torch.ones((num_trials, total_duration20, nb_outputs), dtype=torch.float32)
        else:
            if random.random()>0.5:
                ind_S = 1
            else:
                ind_S = 2
                
            inputs[i,stim_begin[0]:stim_end[0],0] += 10 * SCALE
            inputs[i,stim_begin[0]:stim_end[0],ind_S] += 10 * SCALE
            
            for j in range(nb_states):
                if ind_S == 1:
                    targets[i, response_begin[j]:response_end[j],j] = 1
                else:
                    targets[i, response_begin[j]:response_end[j],-j] = 1
    
            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                for j in range(nb_states):
                    mask[i, response_begin[j]:response_end[j], :] = 1 # ONLY the first read-out active initially
                
                if mask_transition:
                    for j in range(nb_states-1):
                        mask[i, stim_begin[j+1]:stim_end[j+1]+5, :] = 0 # ONLY the first read-out active initially
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
                mask[i, response3_begin:response3_end, 1] = 1
                mask[i, response4_begin:response4_end, 1] = 1
                print('code not adapted')
                stop

            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train

    
    
    
    
    