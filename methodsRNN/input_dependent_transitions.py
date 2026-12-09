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
from itertools import permutations
import math



# Task constants
deltaT = 20.

fixation_duration = 100
stimulus_duration = 200
average_state_duration = 1000
min_state_duration = 300
max_state_duration = 2*average_state_duration-min_state_duration
decision_duration = 20


SCALE = 0.1
std_default = 1e-1  


def setup():
    """
    Call this function whenever changing one of the global task variables (modifies other global variables)
    """
    global fixation_duration_discrete, stimulus_duration_discrete, \
    average_state_duration_discrete,min_state_duration_discrete,max_state_duration_discrete,\
    decision_duration_discrete, total_duration, stim1_begin, stim1_end
    
    fixation_duration_discrete = floor(fixation_duration / deltaT)
    stimulus_duration_discrete = floor(stimulus_duration / deltaT)
    average_state_duration_discrete = floor(average_state_duration / deltaT)
    min_state_duration_discrete = floor(min_state_duration /deltaT)
    max_state_duration_discrete = floor(max_state_duration /deltaT)
    decision_duration_discrete = floor(decision_duration / deltaT)

    stim1_begin = fixation_duration_discrete
    stim1_end = stim1_begin + stimulus_duration_discrete
    total_duration = fixation_duration_discrete + 2*average_state_duration_discrete

setup()



def generate_transition_svoboda_data(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True,sharp=True,single=False):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    
    if single:
        num_trials = 2
    
    nb_stim = 3
    nb_outputs = 2
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration), dtype=torch.float32)
        inputs[:,:,1] = std * torch.randn((num_trials, total_duration), dtype=torch.float32)
        inputs[:,:,2] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
        
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            if sharp:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = fixation_duration_discrete
                            
                response2_begin = response1_end
                response2_end = total_duration
            else:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = response1_end - decision_duration_discrete
                            
                response2_end = total_duration
                response2_begin = response2_end - decision_duration_discrete
                
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            
            
                            
            if single:
                if i == 0:
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, 2] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
                    
                    #targets[i, response1_begin:response1_end,0] = 1 
                    targets[i, response2_begin:response2_end,0] = 1 
                    
                elif i==1:
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, 2] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
                    
                    targets[i, response2_begin:response2_end,1] = 1
            else:
            
            
                if random.random() > 0.5: # 1->3 transition
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, 2] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
                    
                    #targets[i, response1_begin:response1_end,0] = 1 
                    targets[i, response2_begin:response2_end,0] = 1 
                    
                else: # 2->4 transition
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, 2] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, 2] += input_strength * SCALE
                    
                    targets[i, response2_begin:response2_end,1] = 1 
                

            
            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
    
def generate_transition_svoboda_4states_data(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True,sharp=True,single=False):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    
    if single:
        num_trials = 2
    
    nb_stim = 5
    nb_outputs = 4
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,0:4] = std * torch.randn((num_trials, total_duration,4), dtype=torch.float32)
        inputs[:,:,-1] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
        
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
                
            if sharp:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = fixation_duration_discrete
                                
                    response2_begin = response1_end + stimulus_duration_discrete
                    response2_end = total_duration
    
            else:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = response1_end - decision_duration_discrete
                                
                    response2_end = total_duration
                    response2_begin = response2_end - decision_duration_discrete
                
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            
            
                            
            if single:
                if i == 0:
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                    
                    targets[i, response1_begin:response1_end,0] = 1 
                    targets[i, response2_begin:response2_end,2] = 1 
                    
                elif i==1:
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                    
                    targets[i, response1_begin:response1_end,1] = 1 
                    targets[i, response2_begin:response2_end,3] = 1
            else:
            
            
                if random.random() > 0.5: # 1->3 transition
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                    
                    targets[i, response1_begin:response1_end,0] = 1 
                    targets[i, response2_begin:response2_end,2] = 1 
                    
                else: # 2->4 transition
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                    
                    targets[i, response1_begin:response1_end,1] = 1 
                    targets[i, response2_begin:response2_end,3] = 1 
                

            
            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
def generate_transition_svoboda_4states_match20_data(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True,sharp=True,single=False):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    
    if single:
        num_trials = 2
    
    nb_stim = 5
    nb_outputs = 5
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,0:4] = std * torch.randn((num_trials, total_duration,4), dtype=torch.float32)
        inputs[:,:,-1] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
        
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
                
            if sharp:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = fixation_duration_discrete
                                
                    response2_begin = response1_end + stimulus_duration_discrete
                    response2_end = total_duration
    
            else:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = response1_end - decision_duration_discrete
                                
                    response2_end = total_duration
                    response2_begin = response2_end - decision_duration_discrete
                
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            
            
                            
            if single:
                if i == 0:
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                    
                    targets[i, response1_begin:response1_end,0] = 1 
                    targets[i, response2_begin:response2_end,2] = 1 
                    
                elif i==1:
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                    
                    targets[i, response1_begin:response1_end,1] = 1 
                    targets[i, response2_begin:response2_end,3] = 1
            else:
                if random.random() > 0.5: # 1->3 transition
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 0] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                    
                    targets[i, response1_begin:response1_end,0] = 1 
                    targets[i, response2_begin:response2_end,2] = 1 
                    
                else: # 2->4 transition
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, 1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                    
                    targets[i, response1_begin:response1_end,1] = 1 
                    targets[i, response2_begin:response2_end,3] = 1 
                

            
            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
def train_multiple_transitions_2clocks_data(num_trials, nb_states,T, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True, sharp=False, single = False, change_gocue = None):
    
    
    if single:
        num_trials = 2*nb_states
    
    
    nb_stim = nb_states+2
    nb_outputs = nb_states
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,-1] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
        inputs[:,:,-2] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
            if random.random() > 0.5:
                state1_duration = np.random.uniform(min_state_duration, max_state_duration)
                state1_duration_discrete = floor(state1_duration / deltaT)
                
                if sharp:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = fixation_duration_discrete
                                
                    response2_begin = response1_end + stimulus_duration_discrete
                    response2_end = total_duration
    
                else:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = response1_end - decision_duration_discrete
                                
                    response2_end = total_duration
                    response2_begin = response2_end - decision_duration_discrete
                    
                    
                if change_gocue is not None:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + change_gocue
                else:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + stimulus_duration_discrete
                
                if single:
                    if i > nb_states - 1:
                        ind1 = i-nb_states
                    else:
                        ind1 = i
                else:
                    ind1 = np.random.randint(0,T)
                    
                if single:
                    if i > nb_states - 1:
                        if ind1==0:
                            ind2 = nb_states-1
                        else:
                            ind2 = ind1-1
                            
                        if inhibition_release:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -1] = 0
        
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE   
                        
                    else:
                        if ind1==nb_states-1:
                            ind2 = 0
                        else:
                            ind2 = ind1+1
                            
                            
                        if inhibition_release:
                            
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -2] = 0
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                            
                else:
                        
                    if random.random() > 0.5:                
                        if ind1==nb_states-1:
                            ind2 = 0
                        else:
                            ind2 = ind1+1
                            
                            
                        if inhibition_release:
                            
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -2] = 0
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                            
                    else:
                        if ind1==0:
                            ind2 = nb_states-1
                        else:
                            ind2 = ind1-1
                            
                        if inhibition_release:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -1] = 0
        
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE            
            else:
                state1_duration = np.random.uniform(min_state_duration, max_state_duration)
                state1_duration_discrete = floor(state1_duration / deltaT)
                
                if sharp:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = fixation_duration_discrete
                                
                    response2_begin = response1_end+ stimulus_duration_discrete
                    response2_end = total_duration
    
                else:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = response1_end - decision_duration_discrete
                                
                    response2_end = total_duration
                    response2_begin = response2_end - decision_duration_discrete
                    
                    
                if change_gocue is not None:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + change_gocue
                else:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + stimulus_duration_discrete
                
                if single:
                    if i > nb_states - 1:
                        ind1 = i-nb_states
                    else:
                        ind1 = i
                else:
                    ind1 = np.random.randint(0,T)
                    
                if single:
                    if i > nb_states - 1:
                        ind2 = ind1
                        
                            
                        if inhibition_release:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -1] = 0
        
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE   
                        
                    else:
                        ind2=ind1
                            
                            
                        if inhibition_release:
                            
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -2] = 0
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                            
                else:
                        
                    if random.random() > 0.5:                
                        ind2=ind1
                            
                            
                        if inhibition_release:
                            
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -2] = 0
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                            
                    else:
                        ind2=ind1
                            
                        if inhibition_release:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -1] = 0
        
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE    
            
            targets[i, response1_begin:response1_end,ind1] = 1 
            targets[i, response2_begin:response2_end,ind2] = 1 

            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    

    
def generate_transition_data(num_trials, fraction_validation_trials=0., std=std_default,\
    inhibition_release = False, input_strength = 10, fraction_catch_trials=0.,extinction = False):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    
    nb_stim = 2

    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,0] = std * torch.randn((num_trials, total_duration), dtype=torch.float32)
        inputs[:,:,1] = input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
                        
            response1_end = state1_duration_discrete + fixation_duration_discrete
            response1_begin = response1_end - decision_duration_discrete
                        
            response2_end = total_duration
            response2_begin = response2_end - decision_duration_discrete
            
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            if inhibition_release:
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                inputs[i, stim2_begin:stim2_end, 1] = 0
            else:
                inputs[i, stim1_begin:stim1_end, 0] += input_strength * SCALE
                inputs[i, stim2_begin:stim2_end, 1] += input_strength * SCALE
            
            targets[i, response1_begin:response1_end,0] = 1 
            targets[i, response2_begin:response2_end,1] = 1 
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
    


def train_dictionnary_data(num_trials, nb_states, fraction_validation_trials=0., std=std_default,\
     input_strength = 10, fraction_catch_trials=0.,extinction = True,sharp=False):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    
    nb_stim = nb_states
    nb_outputs = nb_states
    inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
        
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            if sharp:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = fixation_duration_discrete
                            
                response2_begin = response1_end
                response2_end = total_duration

            else:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = response1_end - decision_duration_discrete
                            
                response2_end = total_duration
                response2_begin = response2_end - decision_duration_discrete
                
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            ind_first = np.random.randint(0,nb_stim,1)
            inputs[i, stim1_begin:stim1_end, ind_first] += input_strength * SCALE
            
            targets[i, response1_begin:response1_end,ind_first] = 1 
            
            left_indeces_vec = np.delete(np.arange(0,nb_stim),ind_first)
            int_ind_second = np.random.randint(0,nb_stim-1,1)
            ind_second = left_indeces_vec[int_ind_second]
            
            if random.random()>0.5:
                inputs[i, stim2_begin:stim2_end, ind_second] += input_strength * SCALE
                targets[i, response2_begin:response2_end,ind_second] = 1 
            else:
                inputs[i, stim2_begin:stim2_end, ind_second] += 0.5*input_strength * SCALE
                targets[i, response2_begin:response2_end,ind_first] = 1 
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
def train_dictionnary_two_data(num_trials, nb_states, fraction_validation_trials=0., std=std_default,\
     input_strength = 10, fraction_catch_trials=0.,extinction = True,sharp=False):

    """
    inputs_sensory = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    inputs_context = 10*torch.ones((num_trials, total_duration, 1))
    inputs = torch.cat([inputs_sensory, inputs_context], dim=2)
    targets = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    """
    num_trials = 2*nb_states
    nb_stim = nb_states
    nb_outputs = nb_states
    inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
        
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
        
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            if sharp:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = fixation_duration_discrete
                            
                response2_begin = response1_end
                response2_end = total_duration

            else:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = response1_end - decision_duration_discrete
                            
                response2_end = total_duration
                response2_begin = response2_end - decision_duration_discrete
                
            stim2_begin = response1_end
            stim2_end = stim2_begin + stimulus_duration_discrete
            
            ind_first = int(i/2 % nb_states)
            inputs[i, stim1_begin:stim1_end, ind_first] += input_strength * SCALE
            
            targets[i, response1_begin:response1_end,ind_first] = 1 
            
            left_indeces_vec = np.delete(np.arange(0,nb_stim),ind_first)
            int_ind_second = 2
            ind_second = 2
            
            if i % 2 == 0:
                inputs[i, stim2_begin:stim2_end, ind_second] += input_strength * SCALE
                targets[i, response2_begin:response2_end,ind_second] = 1 
            else:
                inputs[i, stim2_begin:stim2_end, ind_second] += 0.5*input_strength * SCALE
                targets[i, response2_begin:response2_end,ind_first] = 1 
            
            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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


def train_multiple_transitions_data(num_trials, nb_states,T, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True, sharp=False, single = False, change_gocue = None,mask_transition=False):
    
    if single:
        num_trials = nb_states
    
    
    nb_stim = nb_states+1
    nb_outputs = nb_states
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,-1] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
        
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            if sharp:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = fixation_duration_discrete
                            
                response2_begin = response1_end
                response2_end = total_duration

            else:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = response1_end - decision_duration_discrete
                            
                response2_end = total_duration
                response2_begin = response2_end - decision_duration_discrete
                
                
            if change_gocue is not None:
                stim2_begin = response1_end
                stim2_end = stim2_begin + change_gocue
            else:
                stim2_begin = response1_end
                stim2_end = stim2_begin + stimulus_duration_discrete
            
            if single:
                ind1 = i
            else:
                ind1 = np.random.randint(0,T)
                
            if ind1==nb_states-1:
                ind2 = 0
            else:
                ind2 = ind1+1
            
            if inhibition_release:
                inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                inputs[i, stim2_begin:stim2_end, -1] = 0
            else:
                inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
            
            targets[i, response1_begin:response1_end,ind1] = 1 
            targets[i, response2_begin:response2_end,ind2] = 1 

            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
                if mask_transition:
                    mask[i, stim2_begin:stim2_end+5, :] = 0 # ONLY the first read-out active initially
                    mask[i, stim2_begin:stim2_end+5, :] = 0
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
    
def train_multiple_transitions_PA_data(num_trials, nb_states,T, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True, sharp=False, single = False, change_gocue = None,mask_transition=False):
    
    if single:
        num_trials = nb_states
    
    nb_stim = nb_states+1
    nb_outputs = nb_states
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,-1] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
            if single:
                state1_duration = np.random.uniform(max_state_duration, max_state_duration)
                state1_duration_discrete = floor(state1_duration / deltaT)
                
                if sharp:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = fixation_duration_discrete
                                
                    response2_begin = response1_end + stimulus_duration_discrete
                    response2_end = total_duration
    
                else:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = response1_end - decision_duration_discrete
                                
                    response2_end = total_duration
                    response2_begin = response2_end - decision_duration_discrete
                    
                if change_gocue is not None:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + change_gocue
                else:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + stimulus_duration_discrete
                
                ind1 = i
                    
                if ind1==nb_states-1:
                    ind2 = 0
                else:
                    ind2 = ind1+1
                
                if inhibition_release:
                    inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                    inputs[i, stim2_begin:stim2_end, -1] = 0
                else:
                    inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                    inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
            
            else:
                if random.random() > 0.5:
                
                    state1_duration = np.random.uniform(min_state_duration, max_state_duration)
                    state1_duration_discrete = floor(state1_duration / deltaT)
                    
                    if sharp:
                        response1_end = state1_duration_discrete + fixation_duration_discrete
                        response1_begin = fixation_duration_discrete
                                    
                        response2_begin = response1_end + stimulus_duration_discrete
                        response2_end = total_duration
        
                    else:
                        response1_end = state1_duration_discrete + fixation_duration_discrete
                        response1_begin = response1_end - decision_duration_discrete
                                    
                        response2_end = total_duration
                        response2_begin = response2_end - decision_duration_discrete
                        
                    if change_gocue is not None:
                        stim2_begin = response1_end
                        stim2_end = stim2_begin + change_gocue
                    else:
                        stim2_begin = response1_end
                        stim2_end = stim2_begin + stimulus_duration_discrete
                    

                    ind1 = np.random.randint(0,T)
                        
                    if ind1==nb_states-1:
                        ind2 = 0
                    else:
                        ind2 = ind1+1
                    
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE
                else:
                    state1_duration = np.random.uniform(min_state_duration, max_state_duration)
                    state1_duration_discrete = floor(state1_duration / deltaT)
                    
                    if sharp:
                        response1_end = state1_duration_discrete + fixation_duration_discrete
                        response1_begin = fixation_duration_discrete
                                    
                        response2_begin = response1_end + stimulus_duration_discrete
                        response2_end = total_duration
        
                    else:
                        response1_end = state1_duration_discrete + fixation_duration_discrete
                        response1_begin = response1_end - decision_duration_discrete
                                    
                        response2_end = total_duration
                        response2_begin = response2_end - decision_duration_discrete
                        
                    if change_gocue is not None:
                        stim2_begin = response1_end
                        stim2_end = stim2_begin + change_gocue
                    else:
                        stim2_begin = response1_end
                        stim2_end = stim2_begin + stimulus_duration_discrete
                    

                    ind1 = np.random.randint(0,T)
                    ind2 = ind1
                    
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                    else:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                    
                    
                
            
            
            targets[i, response1_begin:response1_end,ind1] = 1 
            targets[i, response2_begin:response2_end,ind2] = 1 

            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
                if mask_transition:
                    mask[i, stim2_begin:stim2_end+5, :] = 0 # ONLY the first read-out active initially
                    mask[i, stim2_begin:stim2_end+5, :] = 0
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
    
def train_multiple_transitions_Kclocks_data(num_trials, nb_states,T, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True, sharp=False, single = False, change_gocue = None):
    
    
    if single:
        num_trials = 2*nb_states
    
    
    nb_stim = nb_states+2
    nb_outputs = nb_states
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,-1] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
        inputs[:,:,-2] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
        
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            if sharp:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = fixation_duration_discrete
                            
                response2_begin = response1_end + stimulus_duration_discrete
                response2_end = total_duration

            else:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = response1_end - decision_duration_discrete
                            
                response2_end = total_duration
                response2_begin = response2_end - decision_duration_discrete
                
                
            if change_gocue is not None:
                stim2_begin = response1_end
                stim2_end = stim2_begin + change_gocue
            else:
                stim2_begin = response1_end
                stim2_end = stim2_begin + stimulus_duration_discrete
            
            if single:
                if i > nb_states - 1:
                    ind1 = i-nb_states
                else:
                    ind1 = i
            else:
                ind1 = np.random.randint(0,T)
                
            if single:
                if i > nb_states - 1:
                    if ind1==0:
                        ind2 = nb_states-1
                    else:
                        ind2 = ind1-1
                        
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
    
                    else:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE   
                    
                else:
                    if ind1==nb_states-1:
                        ind2 = 0
                    else:
                        ind2 = ind1+1
                        
                        
                    if inhibition_release:
                        
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -2] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                        
            else:
                    
                if random.random() > 0.5:                
                    if ind1==nb_states-1:
                        ind2 = 0
                    else:
                        ind2 = ind1+1
                        
                        
                    if inhibition_release:
                        
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -2] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                        
                else:
                    if ind1==0:
                        ind2 = nb_states-1
                    else:
                        ind2 = ind1-1
                        
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] = 0
    
                    else:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE            
            
            targets[i, response1_begin:response1_end,ind1] = 1 
            targets[i, response2_begin:response2_end,ind2] = 1 

            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
    
def train_multiple_transitions_Kclocks_PA_data(num_trials, nb_states,T, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True, sharp=False, single = False, change_gocue = None):
    
    
    if single:
        num_trials = 2*nb_states
    
    
    nb_stim = nb_states+2
    nb_outputs = nb_states
    
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,-1] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
        inputs[:,:,-2] = -input_strength*SCALE*torch.ones((num_trials, total_duration), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
            if random.random() > 0.5:
                state1_duration = np.random.uniform(min_state_duration, max_state_duration)
                state1_duration_discrete = floor(state1_duration / deltaT)
                
                if sharp:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = fixation_duration_discrete
                                
                    response2_begin = response1_end + stimulus_duration_discrete
                    response2_end = total_duration
    
                else:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = response1_end - decision_duration_discrete
                                
                    response2_end = total_duration
                    response2_begin = response2_end - decision_duration_discrete
                    
                    
                if change_gocue is not None:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + change_gocue
                else:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + stimulus_duration_discrete
                
                if single:
                    if i > nb_states - 1:
                        ind1 = i-nb_states
                    else:
                        ind1 = i
                else:
                    ind1 = np.random.randint(0,T)
                    
                if single:
                    if i > nb_states - 1:
                        if ind1==0:
                            ind2 = nb_states-1
                        else:
                            ind2 = ind1-1
                            
                        if inhibition_release:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -1] = 0
        
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE   
                        
                    else:
                        if ind1==nb_states-1:
                            ind2 = 0
                        else:
                            ind2 = ind1+1
                            
                            
                        if inhibition_release:
                            
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -2] = 0
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                            
                else:
                        
                    if random.random() > 0.5:                
                        if ind1==nb_states-1:
                            ind2 = 0
                        else:
                            ind2 = ind1+1
                            
                            
                        if inhibition_release:
                            
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -2] = 0
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                            
                    else:
                        if ind1==0:
                            ind2 = nb_states-1
                        else:
                            ind2 = ind1-1
                            
                        if inhibition_release:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -1] = 0
        
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE            
            else:
                state1_duration = np.random.uniform(min_state_duration, max_state_duration)
                state1_duration_discrete = floor(state1_duration / deltaT)
                
                if sharp:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = fixation_duration_discrete
                                
                    response2_begin = response1_end+ stimulus_duration_discrete
                    response2_end = total_duration
    
                else:
                    response1_end = state1_duration_discrete + fixation_duration_discrete
                    response1_begin = response1_end - decision_duration_discrete
                                
                    response2_end = total_duration
                    response2_begin = response2_end - decision_duration_discrete
                    
                    
                if change_gocue is not None:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + change_gocue
                else:
                    stim2_begin = response1_end
                    stim2_end = stim2_begin + stimulus_duration_discrete
                
                if single:
                    if i > nb_states - 1:
                        ind1 = i-nb_states
                    else:
                        ind1 = i
                else:
                    ind1 = np.random.randint(0,T)
                    
                if single:
                    if i > nb_states - 1:
                        ind2 = ind1
                        
                            
                        if inhibition_release:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -1] = 0
        
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE   
                        
                    else:
                        ind2=ind1
                            
                            
                        if inhibition_release:
                            
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -2] = 0
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                            
                else:
                        
                    if random.random() > 0.5:                
                        ind2=ind1
                            
                            
                        if inhibition_release:
                            
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -2] = 0
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -2] += input_strength * SCALE
                            
                    else:
                        ind2=ind1
                            
                        if inhibition_release:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -1] = 0
        
                        else:
                            inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                            #inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE    
            
            targets[i, response1_begin:response1_end,ind1] = 1 
            targets[i, response2_begin:response2_end,ind2] = 1 

            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
    
def train_multiple_transitions_KclocksTrue_PA_data(num_trials, nb_states, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,extinction = True, sharp=False, single = False, change_gocue = None):
    
    nb_contexts = math.factorial(nb_states)-1

    if single:
        num_trials = 2*nb_states*nb_contexts # factor 2 such that the first trials are with transitions, the subsequent without transitions
    
    nb_stim = nb_states+nb_contexts
    nb_outputs = nb_states
    
    all_permutations = list(permutations(range(nb_states)))
    table_1to2 = np.array(all_permutations)[1:,:].T
    print(table_1to2)
    print(table_1to2.shape)
        
    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,nb_states:] = -input_strength*SCALE*torch.ones((num_trials, total_duration,nb_contexts), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
            
            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)
            
            if sharp:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = fixation_duration_discrete
                            
                response2_begin = response1_end
                response2_end = total_duration

            else:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = response1_end - decision_duration_discrete
                            
                response2_end = total_duration
                response2_begin = response2_end - decision_duration_discrete
                
                
            if change_gocue is not None:
                stim2_begin = response1_end
                stim2_end = stim2_begin + change_gocue
            else:
                stim2_begin = response1_end
                stim2_end = stim2_begin + stimulus_duration_discrete
                
                
            if i<nb_states*nb_contexts: # transition
            #if random.random() > 0.5: # transition
                if single:
                    ind1 = i % nb_states
                else:
                    ind1 = np.random.randint(0,nb_states)
                    
                if single:
                    context_number = i // nb_states
                    ind2 = table_1to2[ind1,context_number]
                    
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, nb_states+context_number] = 0
                    
                    else:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, nb_states+context_number] += input_strength * SCALE   
                else:
                    context_number = random.randint(0, nb_contexts-1)
                    ind2 = table_1to2[ind1,context_number]
                        
                    if inhibition_release:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end, nb_states+context_number] = 0
                    else:
                        inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                        inputs[i, stim2_begin:stim2_end,nb_states+context_number] += input_strength * SCALE
                              
            else: # no transition, stay in the same attractor in the absence of clock signal
            
                i_sub = i - nb_states*nb_contexts
                if single:
                    ind1 = i_sub % nb_states
                else:
                    ind1 = np.random.randint(0,nb_states)
                    
                ind2 = ind1
                
                    
                if inhibition_release:
                    inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                    #inputs[i, stim2_begin:stim2_end, -1] = 0
                else:
                    inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                    #inputs[i, stim2_begin:stim2_end, -1] += input_strength * SCALE                               
            
            targets[i, response1_begin:response1_end,ind1] = 1 
            targets[i, response2_begin:response2_end,ind2] = 1 

            mask[i, 0:fixation_duration_discrete, :] = 1
            mask[i, 0:fixation_duration_discrete, :] = 1
            
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, :] = 1 # the second should be active, whatever for the first
            else:
                mask[i, response1_begin:response1_end, :] = 1 # ONLY the first read-out active initially
                mask[i, response2_begin:response2_end, 1] = 1 # the second should be active, whatever for the first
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
    
    
    
 
def train_multiple_transitions_Kclocks_corrected_data(num_trials, nb_states, fraction_validation_trials=0., std=std_default,
    inhibition_release=True, input_strength=10, fraction_catch_trials=0., extinction=True, sharp=False, single=False,
    change_gocue=None, fraction_transition_trials=0.5):

    nb_contexts = math.factorial(nb_states) - 1
    nb_pairs = nb_states * nb_contexts

    if single:
        num_trials = 2 * nb_pairs  # first half with transitions, second half without

    nb_stim = nb_states + nb_contexts
    nb_outputs = nb_states

    all_permutations = list(permutations(range(nb_states)))
    table_1to2 = np.array(all_permutations)[1:, :].T      # (nb_states, nb_contexts)

    # ---- decide trial types and (start_state, context) pairs up front -------------
    if single:
        is_transition = np.arange(num_trials) < nb_pairs
        pair_of_trial = np.arange(num_trials) % nb_pairs
    else:
        nb_transition = int(round(fraction_transition_trials * num_trials))
        is_transition = np.zeros(num_trials, dtype=bool)
        is_transition[:nb_transition] = True
        np.random.shuffle(is_transition)

        # cycle through all pairs, then shuffle -> uniform coverage, no gaps
        reps = int(np.ceil(nb_transition / nb_pairs)) if nb_transition > 0 else 0
        pool = np.tile(np.arange(nb_pairs), reps)[:nb_transition]
        np.random.shuffle(pool)
        pair_of_trial = np.zeros(num_trials, dtype=int)
        pair_of_trial[is_transition] = pool
    # ------------------------------------------------------------------------------

    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:, :, nb_states:] = -input_strength * SCALE * torch.ones(
            (num_trials, total_duration, nb_contexts), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)

    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)

    for i in range(num_trials):
        if random.random() > fraction_catch_trials:

            state1_duration = np.random.uniform(min_state_duration, max_state_duration)
            state1_duration_discrete = floor(state1_duration / deltaT)

            if sharp:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = fixation_duration_discrete

                response2_begin = response1_end
                response2_end = total_duration
            else:
                response1_end = state1_duration_discrete + fixation_duration_discrete
                response1_begin = response1_end - decision_duration_discrete

                response2_end = total_duration
                response2_begin = response2_end - decision_duration_discrete

            if change_gocue is not None:
                stim2_begin = response1_end
                stim2_end = stim2_begin + change_gocue
            else:
                stim2_begin = response1_end
                stim2_end = stim2_begin + stimulus_duration_discrete

            if is_transition[i]:
                pair = int(pair_of_trial[i])
                ind1 = pair % nb_states
                context_number = pair // nb_states
                ind2 = table_1to2[ind1, context_number]

                inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE
                if inhibition_release:
                    inputs[i, stim2_begin:stim2_end, nb_states + context_number] = 0
                else:
                    inputs[i, stim2_begin:stim2_end, nb_states + context_number] += input_strength * SCALE

            else:  # no transition: stay in the same attractor, no clock signal
                ind1 = np.random.randint(0, nb_states)
                ind2 = ind1
                inputs[i, stim1_begin:stim1_end, ind1] += 10 * SCALE

            targets[i, response1_begin:response1_end, ind1] = 1
            targets[i, response2_begin:response2_end, ind2] = 1

            mask[i, 0:fixation_duration_discrete, :] = 1
            if extinction:
                mask[i, response1_begin:response1_end, :] = 1
                mask[i, response2_begin:response2_end, :] = 1
            else:
                mask[i, response1_begin:response1_end, :] = 1
                mask[i, response2_begin:response2_end, ind2] = 1   # was hardcoded `1`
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
    