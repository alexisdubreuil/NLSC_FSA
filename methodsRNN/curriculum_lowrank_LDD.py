#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 31 11:42:44 2023

@author: dubreuil
"""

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
stimulus_duration = 500
min_state_duration = 500
max_state_duration = 2000
non_variable_state_duration = 500
decision_duration = 20


SCALE = 0.1
std_default = 1e-1  
# decision targets


def setup():
    """
    Call this function whenever changing one of the global task variables (modifies other global variables)
    """
    global fixation_duration_discrete, stimulus_duration_discrete, \
    average_state_duration_discrete,min_state_duration_discrete,max_state_duration_discrete,\
    decision_duration_discrete, total_duration,total_duration1,total_duration2,total_duration3,total_duration4, stim1_begin, stim1_end
    
    fixation_duration_discrete = floor(fixation_duration / deltaT)
    stimulus_duration_discrete = floor(stimulus_duration / deltaT)
    min_state_duration_discrete = floor(min_state_duration /deltaT)
    max_state_duration_discrete = floor(max_state_duration /deltaT)
    decision_duration_discrete = floor(decision_duration / deltaT)

    stim1_begin = fixation_duration_discrete
    stim1_end = stim1_begin + stimulus_duration_discrete
    total_duration = fixation_duration_discrete + 3*max_state_duration_discrete
    total_duration1 = fixation_duration_discrete + 1*max_state_duration_discrete
    total_duration2 = fixation_duration_discrete + 2*max_state_duration_discrete
    total_duration3 = fixation_duration_discrete + 3*max_state_duration_discrete
    total_duration4 = fixation_duration_discrete + 4*max_state_duration_discrete
setup()


def input_stepm1(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 1
    nb_items = 1
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = max_state_duration
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 

            
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially

        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    
def input_stepm1_minimal(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 1
    nb_items = 1
    num_trials = 2
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if i > 0:
                
            state1_duration = max_state_duration
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially

        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    


def input_step0(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 2
    nb_items = 2
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = max_state_duration
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            if random.random() > 0.5: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
  
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially

        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    
    
def input_step0_minimal(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 2
    nb_items = 2
    
    num_trials = 3
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if i>0:
                
            state1_duration = max_state_duration
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            if i==1: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
  
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially

        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
        
    
    
    
def input_step1(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 2
    nb_items = 4
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = max_state_duration
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            if random.random() > 0.5: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
                targets[i, response1_begin:response1_end,2] = 1 
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
                targets[i, response1_begin:response1_end,3] = 1 
  
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially

        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    
    
    
def input_step1_minimal(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    num_trials = 2
    nb_stim = 2
    nb_items = 4
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration1), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration1, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration1, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        state1_duration = max_state_duration
        state1_duration_discrete = floor(state1_duration / deltaT)
        
        response1_end = state1_duration_discrete + fixation_duration_discrete
        response1_begin = response1_end - decision_duration_discrete
        
        if i==0: #A-B-C trials, else A'-B-C' trials
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 
            targets[i, response1_begin:response1_end,2] = 1 
        else:
            inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
            targets[i, response1_begin:response1_end,1] = 1 
            targets[i, response1_begin:response1_end,3] = 1 
  
        
        mask[i, 0:fixation_duration_discrete, :] = 1
        if extinction:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
        else:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially

    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]


    return inputs_train, targets_train, mask_train



def input_step2(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 5
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration2, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration2), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration2), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration2), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration2, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration2, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration2, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)

            decision_duration_discrete = state1_duration_discrete - stimulus_duration_discrete
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            decision_duration_discrete = total_duration2 -fixation_duration_discrete- state1_duration_discrete  - stimulus_duration_discrete
            response2_end = total_duration2
            response2_begin = response2_end - decision_duration_discrete
            
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            if random.random() > 0.5: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
                targets[i, response1_begin:response1_end,2] = 1 
                targets[i, response2_begin:response2_end,2] = 1 
                
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
                targets[i, response1_begin:response1_end,3] = 1 
                targets[i, response2_begin:response2_end,3] = 1 
                
            targets[i, response2_begin:response2_end,4] = 1
            
            
            if inhibition_release:
                inputs[i, stim2_begin:stim2_end, 2] = 0
            
            else:
                inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
            
                        
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1
        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    
    
def input_step2_minimal(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    num_trials = 2
    nb_stim = 3
    nb_items = 5
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration2, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration2), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration2), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration2), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration2, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration2, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration2, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
            
        state1_duration = max_state_duration
        state1_duration_discrete = floor(state1_duration / deltaT)
        
        response1_end = state1_duration_discrete + fixation_duration_discrete
        response1_begin = response1_end - decision_duration_discrete
        
        response2_end = total_duration2
        response2_begin = response2_end - decision_duration_discrete
        
        stim2_begin = response1_end
        stim2_end = stim2_begin + stimulus_duration_discrete
        
        if i==0: #A-B-C trials, else A'-B-C' trials
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 
            targets[i, response1_begin:response1_end,2] = 1 
            targets[i, response2_begin:response2_end,2] = 1 
            
        else:
            inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
            targets[i, response1_begin:response1_end,1] = 1 
            targets[i, response1_begin:response1_end,3] = 1 
            targets[i, response2_begin:response2_end,3] = 1 

            
        targets[i, response2_begin:response2_end,4] = 1
        
        
        if inhibition_release:
            inputs[i, stim2_begin:stim2_end, 2] = 0
        
        else:
            inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
        
                    
        mask[i, 0:fixation_duration_discrete, :] = 1
        if extinction:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
        else:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]


    return inputs_train, targets_train, mask_train
    
        
    
    
    
def input_step3(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 7
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration3, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration3), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration3), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration3), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration3, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration3, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration3, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            state2_duration = np.random.uniform(min_state_duration, max_state_duration)
            state2_duration_discrete = floor(state2_duration / deltaT)

            decision_duration_discrete = state1_duration_discrete - stimulus_duration_discrete
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            decision_duration_discrete = state2_duration_discrete - stimulus_duration_discrete
            response2_end = state2_duration_discrete + state1_duration_discrete + fixation_duration_discrete
            response2_begin = response2_end - decision_duration_discrete
            
            decision_duration_discrete = total_duration3 -fixation_duration_discrete- state2_duration_discrete -  state1_duration_discrete - stimulus_duration_discrete
            response3_end = total_duration3
            response3_begin = response3_end - decision_duration_discrete
            
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            stim3_begin = response2_end
            stim3_end = stim3_begin + stimulus_duration_discrete
            
            if random.random() > 0.5: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
                targets[i, response1_begin:response1_end,2] = 1 
                targets[i, response2_begin:response2_end,2] = 1 
                targets[i, response3_begin:response3_end,5] = 1 
                
                
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
                targets[i, response1_begin:response1_end,3] = 1 
                targets[i, response2_begin:response2_end,3] = 1 
                targets[i, response3_begin:response3_end,6] = 1
                
            targets[i, response2_begin:response2_end,4] = 1
            
            
            if inhibition_release:
                inputs[i, stim2_begin:stim2_end, 2] = 0
                inputs[i, stim3_begin:stim3_end, 2] = 0
            else:
                inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
                inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
            
                        
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
                mask[i, response3_begin:response3_end, :] = 1
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1
                mask[i, response3_begin:response3_end, :] = 1
        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    
    
    
    
    
def input_step3_minimal(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    num_trials = 2
    nb_stim = 3
    nb_items = 7
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration3, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration3), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration3), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration3), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration3, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration3, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration3, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
            
        state1_duration = max_state_duration
        state1_duration_discrete = floor(state1_duration / deltaT)
        
        state2_duration = max_state_duration
        state2_duration_discrete = floor(state2_duration / deltaT)

        decision_duration_discrete = state1_duration_discrete - stimulus_duration_discrete
        response1_end = state1_duration_discrete + fixation_duration_discrete
        response1_begin = response1_end - decision_duration_discrete
        
        decision_duration_discrete = state2_duration_discrete - stimulus_duration_discrete
        response2_end = state2_duration_discrete + state1_duration_discrete + fixation_duration_discrete
        response2_begin = response2_end - decision_duration_discrete
        
        decision_duration_discrete = total_duration3 -fixation_duration_discrete- state2_duration_discrete -  state1_duration_discrete - stimulus_duration_discrete
        response3_end = total_duration3
        response3_begin = response3_end - decision_duration_discrete
        
        stim2_begin = response1_end
        stim2_end = stim2_begin + stimulus_duration_discrete
        
        stim3_begin = response2_end
        stim3_end = stim3_begin + stimulus_duration_discrete
        
        if i==0: #A-B-C trials, else A'-B-C' trials
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 
            targets[i, response1_begin:response1_end,2] = 1 
            targets[i, response2_begin:response2_end,2] = 1 
            targets[i, response3_begin:response3_end,5] = 1 
            
            
        else:
            inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
            targets[i, response1_begin:response1_end,1] = 1 
            targets[i, response1_begin:response1_end,3] = 1 
            targets[i, response2_begin:response2_end,3] = 1 
            targets[i, response3_begin:response3_end,6] = 1
            
        targets[i, response2_begin:response2_end,4] = 1
        
        
        if inhibition_release:
            inputs[i, stim2_begin:stim2_end, 2] = 0
            inputs[i, stim3_begin:stim3_end, 2] = 0
        else:
            inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
            inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
        
                    
        mask[i, 0:fixation_duration_discrete, :] = 1
        if extinction:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            mask[i, response3_begin:response3_end, :] = 1
        else:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1

    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]


    return inputs_train, targets_train, mask_train
    
    
    
def input_step3_sustained(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 7
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration3, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration3), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration3), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration3), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration3, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration3, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration3, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            state2_duration = np.random.uniform(min_state_duration, max_state_duration)
            state2_duration_discrete = floor(state2_duration / deltaT)

            decision_duration_discrete = state1_duration_discrete - stimulus_duration_discrete
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            decision_duration_discrete = state2_duration_discrete - stimulus_duration_discrete
            response2_end = state2_duration_discrete + state1_duration_discrete + fixation_duration_discrete
            response2_begin = response2_end - decision_duration_discrete
            
            decision_duration_discrete = total_duration3 -fixation_duration_discrete- state2_duration_discrete -  state1_duration_discrete - stimulus_duration_discrete
            response3_end = total_duration3
            response3_begin = response3_end - decision_duration_discrete
            
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            stim3_begin = response2_end
            stim3_end = stim3_begin + stimulus_duration_discrete
            
            if random.random() > 0.5: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
                targets[i, response1_begin:response1_end,2] = 1 
                targets[i, response2_begin:response2_end,2] = 1 
                targets[i, response3_begin:response3_end,2] = 1 
                targets[i, response3_begin:response3_end,5] = 1 
                
                
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
                targets[i, response1_begin:response1_end,3] = 1 
                targets[i, response2_begin:response2_end,3] = 1 
                targets[i, response3_begin:response3_end,3] = 1 
                targets[i, response3_begin:response3_end,6] = 1
                
            targets[i, response2_begin:response2_end,4] = 1
            
            
            if inhibition_release:
                inputs[i, stim2_begin:stim2_end, 2] = 0
                inputs[i, stim3_begin:stim3_end, 2] = 0
            else:
                inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
                inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
            
                        
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
                mask[i, response3_begin:response3_end, :] = 1
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1
                mask[i, response3_begin:response3_end, :] = 1
        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train  
    
    
    
    
def input_step3_sustained_minimal(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 7
    num_trials = 2
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration3, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration3), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration3), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration3), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration3, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration3, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration3, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
            
        state1_duration = max_state_duration
        state1_duration_discrete = floor(state1_duration / deltaT)
        
        state2_duration = max_state_duration
        state2_duration_discrete = floor(state2_duration / deltaT)

        decision_duration_discrete = state1_duration_discrete - stimulus_duration_discrete
        response1_end = state1_duration_discrete + fixation_duration_discrete
        response1_begin = response1_end - decision_duration_discrete
        
        decision_duration_discrete = state2_duration_discrete - stimulus_duration_discrete
        response2_end = state2_duration_discrete + state1_duration_discrete + fixation_duration_discrete
        response2_begin = response2_end - decision_duration_discrete
        
        decision_duration_discrete = total_duration3 -fixation_duration_discrete- state2_duration_discrete -  state1_duration_discrete - stimulus_duration_discrete
        response3_end = total_duration3
        response3_begin = response3_end - decision_duration_discrete
        
        stim2_begin = response1_end
        stim2_end = stim2_begin + stimulus_duration_discrete
        
        stim3_begin = response2_end
        stim3_end = stim3_begin + stimulus_duration_discrete
        
        if i==0: #A-B-C trials, else A'-B-C' trials
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 
            targets[i, response1_begin:response1_end,2] = 1 
            targets[i, response2_begin:response2_end,2] = 1 
            targets[i, response3_begin:response3_end,2] = 1 
            targets[i, response3_begin:response3_end,5] = 1 
            
            
        else:
            inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
            targets[i, response1_begin:response1_end,1] = 1 
            targets[i, response1_begin:response1_end,3] = 1 
            targets[i, response2_begin:response2_end,3] = 1 
            targets[i, response3_begin:response3_end,3] = 1 
            targets[i, response3_begin:response3_end,6] = 1
            
        targets[i, response2_begin:response2_end,4] = 1
        
        
        if inhibition_release:
            inputs[i, stim2_begin:stim2_end, 2] = 0
            inputs[i, stim3_begin:stim3_end, 2] = 0
        else:
            inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
            inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
        
                    
        mask[i, 0:fixation_duration_discrete, :] = 1
        if extinction:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            mask[i, response3_begin:response3_end, :] = 1
        else:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1
            mask[i, response3_begin:response3_end, :] = 1
    else:
        mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train    
    
def input_dependent_LDD_minimalset_data(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 5
    num_trials = 2
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_items), dtype=torch.float32)
        
    for i in range(2):
        state1_duration = max_state_duration
        state1_duration_discrete = floor(state1_duration / deltaT)

        
        response1_end = state1_duration_discrete + fixation_duration_discrete
        response1_begin = response1_end - decision_duration_discrete
        
        response2_end = state1_duration_discrete + state2_duration_discrete + fixation_duration_discrete
        response2_begin = response2_end - decision_duration_discrete
                    
        response3_end = total_duration
        response3_begin = response3_end - decision_duration_discrete
        
        stim2_begin = response1_end
        stim2_end = stim2_begin + stimulus_duration_discrete
        
        stim3_begin = response2_end
        stim3_end = stim3_begin + stimulus_duration_discrete
        
        if i==0: #A-B-C trials, else A'-B-C' trials
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 
            targets[i, response3_begin:response3_end,3] = 1 
        else:
            inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
            targets[i, response1_begin:response1_end,1] = 1 
            targets[i, response3_begin:response3_end,4] = 1 
            
        if inhibition_release:
            inputs[i, stim2_begin:stim2_end, 2] = 0
            inputs[i, stim3_begin:stim3_end, 2] = 0
        else:
            inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
            inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
        
        targets[i, response2_begin:response2_end,2] = 1 
        
        mask[i, 0:fixation_duration_discrete, :] = 1
        if extinction:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            mask[i, response3_begin:response3_end, :] = 1
        else:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, 2:] = 1 # the second should be active, whatever for the first
            mask[i, response3_begin:response3_end, 2:] = 1
    else:
        mask[i, :, :] = 1
            
    inputs_train= inputs
    targets_train = targets
    mask_train = mask


    return inputs_train, targets_train, mask_train



def input_dependent_LDD_length4_data(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 6

    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration4, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration4), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration4), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration4), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration4, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration4, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration4, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
                        
            state2_duration = np.random.uniform(min_state_duration, max_state_duration)
            state2_duration_discrete = floor(state2_duration / deltaT)
            
            state3_duration = np.random.uniform(min_state_duration, max_state_duration)
            state3_duration_discrete = floor(state3_duration / deltaT)
            
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            response2_end = state1_duration_discrete + state2_duration_discrete + fixation_duration_discrete
            response2_begin = response2_end - decision_duration_discrete
                        
            response3_end = state1_duration_discrete + state2_duration_discrete + state3_duration_discrete + fixation_duration_discrete
            response3_begin = response3_end - decision_duration_discrete
            
            response4_end = total_duration4
            response4_begin = response4_end - decision_duration_discrete
            
            #print(response1_end,response2_end,response3_end,response4_end)
            
            
            
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            stim3_begin = response2_end
            stim3_end = stim3_begin + stimulus_duration_discrete
            
            stim4_begin = response3_end
            stim4_end = stim4_begin + stimulus_duration_discrete
            
            if random.random() > 0.5: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
                targets[i, response3_begin:response3_end,3] = 1 
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
                targets[i, response3_begin:response3_end,4] = 1 

                
            if inhibition_release:
                inputs[i, stim2_begin:stim2_end, 2] = 0
                inputs[i, stim3_begin:stim3_end, 2] = 0
                inputs[i, stim4_begin:stim4_end, 2] = 0
            else:
                inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
                inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
                inputs[i, stim4_begin:stim4_end, 2] += input_strength * SCALE

            targets[i, response2_begin:response2_end,2] = 1 
            targets[i, response4_begin:response4_end,5] = 1
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
                mask[i, response3_begin:response3_end, :] = 1
                mask[i, response4_begin:response4_end, :] = 1
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 2:] = 1 # the second should be active, whatever for the first
                mask[i, response3_begin:response3_end, 2:] = 1
                mask[i, response4_begin:response4_end, 2:] = 1

        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    


def input_dependent_LDD_length4_minimalset_data(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 6
    num_trials = 2
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration4, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration4), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration4), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration4), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration4, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration4, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration4, nb_items), dtype=torch.float32)
        
    for i in range(2):
            
        state1_duration = max_state_duration
        state1_duration_discrete = floor(state1_duration / deltaT)
                    
        state2_duration = max_state_duration
        state2_duration_discrete = floor(state2_duration / deltaT)
        
        state3_duration = max_state_duration
        state3_duration_discrete = floor(state3_duration / deltaT)
        
        response1_end = state1_duration_discrete + fixation_duration_discrete
        response1_begin = response1_end - decision_duration_discrete
        
        response2_end = state1_duration_discrete + state2_duration_discrete + fixation_duration_discrete
        response2_begin = response2_end - decision_duration_discrete
                    
        response3_end = state1_duration_discrete + state2_duration_discrete + state3_duration_discrete + fixation_duration_discrete
        response3_begin = response3_end - decision_duration_discrete
        
        response4_end = total_duration4
        response4_begin = response4_end - decision_duration_discrete
        
        #print(response1_end,response2_end,response3_end,response4_end)
        
        
        
        stim2_begin = response1_end
        stim2_end = stim2_begin + stimulus_duration_discrete
        
        stim3_begin = response2_end
        stim3_end = stim3_begin + stimulus_duration_discrete
        
        stim4_begin = response3_end
        stim4_end = stim4_begin + stimulus_duration_discrete
        
        if i==0: #A-B-C trials, else A'-B-C' trials
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 
            targets[i, response3_begin:response3_end,3] = 1 
        else:
            inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
            targets[i, response1_begin:response1_end,1] = 1 
            targets[i, response3_begin:response3_end,4] = 1 

            
        if inhibition_release:
            inputs[i, stim2_begin:stim2_end, 2] = 0
            inputs[i, stim3_begin:stim3_end, 2] = 0
            inputs[i, stim4_begin:stim4_end, 2] = 0
        else:
            inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
            inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
            inputs[i, stim4_begin:stim4_end, 2] += input_strength * SCALE

        targets[i, response2_begin:response2_end,2] = 1 
        targets[i, response4_begin:response4_end,5] = 1
        
        mask[i, 0:fixation_duration_discrete, :] = 1
        if extinction:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            mask[i, response3_begin:response3_end, :] = 1
            mask[i, response4_begin:response4_end, :] = 1
        else:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, 2:] = 1 # the second should be active, whatever for the first
            mask[i, response3_begin:response3_end, 2:] = 1
            mask[i, response4_begin:response4_end, 2:] = 1


            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]


    return inputs_train, targets_train, mask_train



def input_dependent_LDD_length4_hiddenRO_data(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 6

    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration4, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration4), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration4), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration4), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration4, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration4, nb_items+2), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration4, nb_items+2), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
                        
            state2_duration = np.random.uniform(min_state_duration, max_state_duration)
            state2_duration_discrete = floor(state2_duration / deltaT)
            
            state3_duration = np.random.uniform(min_state_duration, max_state_duration)
            state3_duration_discrete = floor(state3_duration / deltaT)
            
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            response2_end = state1_duration_discrete + state2_duration_discrete + fixation_duration_discrete
            response2_begin = response2_end - decision_duration_discrete
                        
            response3_end = state1_duration_discrete + state2_duration_discrete + state3_duration_discrete + fixation_duration_discrete
            response3_begin = response3_end - decision_duration_discrete
            
            response4_end = total_duration4
            response4_begin = response4_end - decision_duration_discrete
            
            #print(response1_end,response2_end,response3_end,response4_end)
            
            
            
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            stim3_begin = response2_end
            stim3_end = stim3_begin + stimulus_duration_discrete
            
            stim4_begin = response3_end
            stim4_end = stim4_begin + stimulus_duration_discrete
            
            if random.random() > 0.5: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
                targets[i, response3_begin:response3_end,3] = 1 
                targets[i, response1_begin:response1_end,6] = 1 
                targets[i, response2_begin:response2_end,6] = 1 
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
                targets[i, response3_begin:response3_end,4] = 1 
                targets[i, response1_begin:response1_end,7] = 1 
                targets[i, response2_begin:response2_end,7] = 1 

                
            if inhibition_release:
                inputs[i, stim2_begin:stim2_end, 2] = 0
                inputs[i, stim3_begin:stim3_end, 2] = 0
                inputs[i, stim4_begin:stim4_end, 2] = 0
            else:
                inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
                inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
                inputs[i, stim4_begin:stim4_end, 2] += input_strength * SCALE

            targets[i, response2_begin:response2_end,2] = 1 
            targets[i, response4_begin:response4_end,5] = 1
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
                mask[i, response3_begin:response3_end, :] = 1
                mask[i, response4_begin:response4_end, :] = 1
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 2:] = 1 # the second should be active, whatever for the first
                mask[i, response3_begin:response3_end, 2:] = 1
                mask[i, response4_begin:response4_end, 2:] = 1

        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    

def input_dependent_LDD_length4_hiddenRO_minimalset_data(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 6
    num_trials = 2
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration4, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration4), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration4), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration4), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration4, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration4, nb_items+2), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration4, nb_items+2), dtype=torch.float32)
        
    for i in range(num_trials):
            
        state1_duration = max_state_duration
        state1_duration_discrete = floor(state1_duration / deltaT)
                    
        state2_duration = max_state_duration
        state2_duration_discrete = floor(state2_duration / deltaT)
        
        state3_duration = max_state_duration
        state3_duration_discrete = floor(state3_duration / deltaT)
        
        response1_end = state1_duration_discrete + fixation_duration_discrete
        response1_begin = response1_end - decision_duration_discrete
        
        response2_end = state1_duration_discrete + state2_duration_discrete + fixation_duration_discrete
        response2_begin = response2_end - decision_duration_discrete
                    
        response3_end = state1_duration_discrete + state2_duration_discrete + state3_duration_discrete + fixation_duration_discrete
        response3_begin = response3_end - decision_duration_discrete
        
        response4_end = total_duration4
        response4_begin = response4_end - decision_duration_discrete
        
        #print(response1_end,response2_end,response3_end,response4_end)
        
        
        
        stim2_begin = response1_end
        stim2_end = stim2_begin + stimulus_duration_discrete
        
        stim3_begin = response2_end
        stim3_end = stim3_begin + stimulus_duration_discrete
        
        stim4_begin = response3_end
        stim4_end = stim4_begin + stimulus_duration_discrete
        
        if i==0: #A-B-C trials, else A'-B-C' trials
            inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
            targets[i, response1_begin:response1_end,0] = 1 
            targets[i, response3_begin:response3_end,3] = 1 
            targets[i, response1_begin:response1_end,6] = 1 
            targets[i, response2_begin:response2_end,6] = 1 
        else:
            inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
            targets[i, response1_begin:response1_end,1] = 1 
            targets[i, response3_begin:response3_end,4] = 1 
            targets[i, response1_begin:response1_end,7] = 1 
            targets[i, response2_begin:response2_end,7] = 1 

            
        if inhibition_release:
            inputs[i, stim2_begin:stim2_end, 2] = 0
            inputs[i, stim3_begin:stim3_end, 2] = 0
            inputs[i, stim4_begin:stim4_end, 2] = 0
        else:
            inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
            inputs[i, stim3_begin:stim3_end, 2] += input_strength * SCALE
            inputs[i, stim4_begin:stim4_end, 2] += input_strength * SCALE

        targets[i, response2_begin:response2_end,2] = 1 
        targets[i, response4_begin:response4_end,5] = 1
        
        mask[i, 0:fixation_duration_discrete, :] = 1
        if extinction:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            mask[i, response3_begin:response3_end, :] = 1
            mask[i, response4_begin:response4_end, :] = 1
        else:
            mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
            mask[i, response2_begin:response2_end, 2:] = 1 # the second should be active, whatever for the first
            mask[i, response3_begin:response3_end, 2:] = 1
            mask[i, response4_begin:response4_end, 2:] = 1

    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]


    return inputs_train, targets_train, mask_train
    


def input_svoboda(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """

    nb_stim = 3
    nb_items = 4
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration2, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration2), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration2), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration2), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration2, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration2, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration2, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)

            decision_duration_discrete = state1_duration_discrete - stimulus_duration_discrete
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            decision_duration_discrete = total_duration2 -fixation_duration_discrete- state1_duration_discrete  - stimulus_duration_discrete
            response2_end = total_duration2
            response2_begin = response2_end - decision_duration_discrete
            
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            if random.random() > 0.5: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
                targets[i, response2_begin:response2_end,2] = 1 
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
                targets[i, response2_begin:response2_end,3] = 1 
                            
            
            if inhibition_release:
                inputs[i, stim2_begin:stim2_end, 2] = 0
            else:
                inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
            
                        
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1
        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train

def input_svoboda_minimal(fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction=True):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    num_trials = 2
    nb_stim = 3
    nb_items = 4
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration2, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration2), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration2), dtype=torch.float32)
        inputs[:,:,2] = input_strength*SCALE*torch.ones((num_trials, total_duration2), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration2, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration2, nb_items), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration2, nb_items), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)

            decision_duration_discrete = state1_duration_discrete - stimulus_duration_discrete
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
            
            decision_duration_discrete = total_duration2 -fixation_duration_discrete- state1_duration_discrete  - stimulus_duration_discrete
            response2_end = total_duration2
            response2_begin = response2_end - decision_duration_discrete
            
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            if i==0: #A-B-C trials, else A'-B-C' trials
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                targets[i, response1_begin:response1_end,0] = 1 
                targets[i, response2_begin:response2_end,2] = 1 
            else:
                inputs[i, stim1_begin:stim1_end, 1] += input_strength * SCALE
                targets[i, response1_begin:response1_end,1] = 1 
                targets[i, response2_begin:response2_end,3] = 1 
                            
            
            if inhibition_release:
                inputs[i, stim2_begin:stim2_end, 2] = 0
            else:
                inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
            
                        
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1
        else:
            mask[i, :, :] = 1
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train




    