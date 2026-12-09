#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 21 10:10:01 2022

@author: dubreuil
"""
from math import floor
import random
import torch
import numpy as np
import matplotlib
import scipy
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
stimulus_duration = 200
min_state_duration = 500
max_state_duration = 1000
decision_duration = 20
average_state_duration = 1000


SCALE = 0.1
std_default = 1e-1  
# decision targets





def setup():
    """
    Call this function whenever changing one of the global task variables (modifies other global variables)
    """
    global fixation_duration_discrete, stimulus_duration_discrete, \
    average_state_duration_discrete,min_state_duration_discrete,max_state_duration_discrete,\
    decision_duration_discrete, total_duration, stim1_begin, stim1_end
    
    fixation_duration_discrete = floor(fixation_duration / deltaT)
    stimulus_duration_discrete = floor(stimulus_duration / deltaT)
    min_state_duration_discrete = floor(min_state_duration /deltaT)
    max_state_duration_discrete = floor(max_state_duration /deltaT)
    decision_duration_discrete = floor(decision_duration / deltaT)
    average_state_duration_discrete = floor(average_state_duration / deltaT)
    
    stim1_begin = fixation_duration_discrete
    stim1_end = stim1_begin + stimulus_duration_discrete
    total_duration = fixation_duration_discrete + 2*average_state_duration_discrete


setup()


def vonmises(x,mu,kappa):
    num = np.exp(kappa*np.cos(x-mu))
    denom = 2*np.pi*scipy.special.iv(0, kappa)
    return num/denom

def _von_mises_bump(angles, mu, kappa):
    """
    Vectorized von Mises bump profile.
    angles : (nb_neurons,) preferred angles of the neurons
    mu     : scalar or (T,) array of bump center(s)
    returns: (nb_neurons,) if mu is scalar, else (T, nb_neurons)
    """
    mu = np.atleast_1d(mu).astype(np.float64)
    profile = np.exp(kappa * np.cos(angles[None, :] - mu[:, None])) / (2 * np.pi * np.i0(kappa))
    return profile[0] if profile.shape[0] == 1 else profile


def generate_moving_bump_data(num_trials,nb_output_neurons,kappa):
    total_duration = 100
    ind_start_decision = total_duration-50  
    nb_input_neurons = nb_output_neurons+2
    #num_trials = nb_output_neurons
    inputs = torch.zeros((num_trials, total_duration, nb_input_neurons), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_output_neurons), dtype=torch.float32)
    
    mask = torch.ones((num_trials, total_duration, nb_output_neurons), dtype=torch.float32)
    
    # define task epochs
    stim_init = 10
    first_epoch_start = 20
    second_epoch_start = 40
    third_epoch_start = 60
    fourth_epoch_start = 80

    delta_angle = 2*np.pi/nb_output_neurons
    all_angles = np.arange(-np.pi,np.pi,delta_angle)
    for i in range(num_trials):
        mu = -np.pi + i*delta_angle
        profile = vonmises(all_angles,mu,kappa)
        inputs[i,stim_init,0:nb_output_neurons] = torch.from_numpy(profile/np.max(profile))
        targets[i,stim_init:first_epoch_start,:] = torch.from_numpy(profile/np.max(profile))
        
        # first epoch
        if np.random.rand()>0.33:
            if np.random.rand()>0.5:
                inputs[i,first_epoch_start-1:second_epoch_start-1,nb_output_neurons]=1
                for j in range(20):
                    mu += delta_angle
                    #print(mu)
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,first_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
            else:

                inputs[i,first_epoch_start-1:second_epoch_start-1,nb_output_neurons+1]=1
                for j in range(20):
                    mu -= delta_angle
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,first_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
        else:
            targets[i,first_epoch_start:second_epoch_start,:] = torch.from_numpy(profile/np.max(profile))

        # second epoch
        if np.random.rand()>0.33:
            if np.random.rand()>0.5:
                #print('cw')
                inputs[i,second_epoch_start-1:third_epoch_start-1,nb_output_neurons]=1
                for j in range(20):
                    mu += delta_angle
                    #print(mu)
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,second_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
            else:
                #print('ccw')

                inputs[i,second_epoch_start-1:third_epoch_start-1,nb_output_neurons+1]=1
                for j in range(20):
                    mu -= delta_angle
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,second_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
        else:
            #print('no move')
            targets[i,second_epoch_start:third_epoch_start,:] = torch.from_numpy(profile/np.max(profile))


        # third epoch
        if np.random.rand()>0.33:
            if np.random.rand()>0.5:
                #print('cw')
                inputs[i,third_epoch_start-1:fourth_epoch_start-1,nb_output_neurons]=1
                for j in range(20):
                    mu += delta_angle
                    #print(mu)
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,third_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
            else:
                #print('ccw')

                inputs[i,third_epoch_start-1:fourth_epoch_start-1,nb_output_neurons+1]=1
                for j in range(20):
                    mu -= delta_angle
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,third_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
        else:
            #print('no move')
            targets[i,third_epoch_start:fourth_epoch_start,:] = torch.from_numpy(profile/np.max(profile))


        # fourth epoch
        if np.random.rand()>0.33:
            if np.random.rand()>0.5:
                #print('cw')
                inputs[i,fourth_epoch_start-1:total_duration-1,nb_output_neurons]=1
                for j in range(20):
                    mu += delta_angle
                    #print(mu)
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,fourth_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
            else:
                #print('ccw')

                inputs[i,fourth_epoch_start-1:total_duration-1,nb_output_neurons+1]=1
                for j in range(20):
                    mu -= delta_angle
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,fourth_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
        else:
            #print('no move')
            targets[i,fourth_epoch_start:total_duration,:] = torch.from_numpy(profile/np.max(profile))






    return inputs, targets, mask


def generate_static_bump_data(num_trials,nb_output_neurons,kappa):
    total_duration = 100
    ind_start_decision = total_duration-50
    nb_input_neurons = nb_output_neurons
    nb_stim = nb_output_neurons
    #num_trials = nb_output_neurons
    inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_output_neurons), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_output_neurons), dtype=torch.float32)
   
    delta_angle = 2*np.pi/nb_output_neurons
    all_angles = np.arange(-np.pi,np.pi,delta_angle)
    for i in range(num_trials):
        mu = -np.pi + i*delta_angle
        profile = vonmises(all_angles,mu,kappa)
        inputs[i,10,:] = (1+ (1*(np.random.rand()-0.5)))*torch.from_numpy(profile/np.max(profile))
        targets[i,ind_start_decision:total_duration,:] = torch.from_numpy(profile/np.max(profile))
        targets[i,ind_start_decision:total_duration,:] = torch.from_numpy(profile/np.max(profile))
    mask[:,0:10,:]=1
    mask[:,ind_start_decision:total_duration,:]=1
    
    return inputs, targets, mask
    
def generate_head_rotation_data(num_trials, nb_states, nb_switches=10, fraction_validation_trials=0., std=std_default,\
    inhibition_release = True, input_strength = 10, fraction_catch_trials=0.,return_input_output_timings=False):
 
    nb_stim = 2 + nb_states
    total_duration = fixation_duration_discrete + (nb_switches+1)*max_state_duration_discrete

    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,0:nb_states] = std * torch.randn((num_trials, total_duration,nb_states), dtype=torch.float32)
        inputs[:,:,nb_states:] = -input_strength*SCALE*torch.ones((num_trials, total_duration,2), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_states), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_states), dtype=torch.float32)
        
    state_durations = np.zeros((nb_switches+1,))
    response_end = np.zeros((nb_switches+1,))
    stim_begin = np.zeros((nb_switches+1,))
    
    for i in range(num_trials):
        if random.random() > fraction_catch_trials:
                
            for j in range(nb_switches+1):
                state_duration = np.random.uniform(min_state_duration, max_state_duration)
                state_durations[j] = floor(state_duration / deltaT)
                
            response_end[0] = fixation_duration_discrete + state_durations[0]
            for j in range(nb_switches):
                response_end[j+1] = response_end[j] + state_durations[j+1]
                
            response_begin = response_end - decision_duration_discrete
             
            stim_begin[0] = fixation_duration_discrete
            for j in range(nb_switches):
                stim_begin[j+1] = stim_begin[j] + state_durations[j]
            
            stim_end = stim_begin + stimulus_duration_discrete

            start_bump = 10
            
            inputs[i, int(stim_begin[0]):int(stim_end[0]),int(start_bump)] += 10 * SCALE
            track_bump = start_bump
            track_bump_vec = np.zeros((nb_switches+1,1))
            track_bump_vec[0] = start_bump
            targets[i, int(response_begin[0]):int(response_end[0]),int(track_bump)] = 1 
            #print(int(track_bump))
            for j in range(nb_switches):
                if track_bump == 0:
                    v = +1
                elif track_bump == nb_states-1:
                    v = -1
                else:
                    v = int((np.random.randint(0,2)-0.5)*2)
                    
                v_input = int((v+1)/2) # transform v into an indeces to select the correct input to light up
                track_bump += v  # to decide which output should be on
                track_bump_vec[j+1] = track_bump
                if inhibition_release:
                    inputs[i, int(stim_begin[j+1]):int(stim_end[j+1]), int(nb_states + v_input)] = 0
                else:
                    inputs[i, int(stim_begin[j+1]):int(stim_end[j+1]), int(nb_states + v_input)] += input_strength * SCALE
            
            
            
                #print(int(track_bump))
                targets[i, int(response_begin[j+1]):int(response_end[j+1]),int(track_bump)] = 1 
                
            mask[i, 0:fixation_duration_discrete, :] = 1
            for j in range(nb_switches+1):
                mask[i, int(response_begin[j]):int(response_end[j]), :] = 1

        else:
            mask[i, :, :] = 1
            
            
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0. and not return_input_output_timings:
        return inputs_train, targets_train, mask_train
    elif fraction_validation_trials == 0. and return_input_output_timings:
        return inputs_train, targets_train, mask_train, stim_begin, stim_end, response_begin, response_end, track_bump_vec
    
    
    
def generate_head_rotation_fw_bw_data(nb_states, std=std_default, inhibition_release = True, input_strength = 10):
    num_trials = 2 
    fraction_validation_trials = 0
    nb_stim = 2 + nb_states
    nb_switches= nb_states -1
    total_duration = fixation_duration_discrete + (nb_switches+1)*max_state_duration_discrete

    if inhibition_release:
        inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
        inputs[:,:,0:nb_states] = std * torch.randn((num_trials, total_duration,nb_states), dtype=torch.float32)
        inputs[:,:,nb_states:] = -input_strength*SCALE*torch.ones((num_trials, total_duration,2), dtype=torch.float32)
    else:
        inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
        
    targets = torch.zeros((num_trials, total_duration, nb_states), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_states), dtype=torch.float32)
        
    state_durations = np.zeros((nb_switches+1,))
    response_end = np.zeros((nb_switches+1,))
    stim_begin = np.zeros((nb_switches+1,))
    print(state_durations.shape)
    print(state_durations[-1])
    print(total_duration)
    for i in range(num_trials):
        if i == 0:
            for j in range(nb_switches+1):
                state_duration = max_state_duration
                state_durations[j] = floor(state_duration / deltaT)
                
            response_end[0] = fixation_duration_discrete + state_durations[0]
            for j in range(nb_switches):
                response_end[j+1] = response_end[j] + state_durations[j+1]
                
            response_begin = response_end - decision_duration_discrete
             
            stim_begin[0] = fixation_duration_discrete
            for j in range(nb_switches):
                stim_begin[j+1] = stim_begin[j] + state_durations[j]
            
            stim_end = stim_begin + stimulus_duration_discrete
    
            start_bump = 0
            
            inputs[i, int(stim_begin[0]):int(stim_end[0]),int(start_bump)] += input_strength * SCALE
            track_bump = start_bump
            targets[i, int(response_begin[0]):int(response_end[0]),int(track_bump)] = 1 
            #print(int(track_bump))
            for j in range(nb_switches):
                v = +1
                v_input = int((v+1)/2) # transform v into an indeces to select the correct input to light up
                track_bump += v  # to decide which output should be on
                
                if inhibition_release:
                    inputs[i, int(stim_begin[j+1]):int(stim_end[j+1]), int(nb_states + v_input)] = 0
                else:
                    inputs[i, int(stim_begin[j+1]):int(stim_end[j+1]), int(nb_states + v_input)] += input_strength * SCALE

                #print(int(track_bump))
                targets[i, int(response_begin[j+1]):int(response_end[j+1]),int(track_bump)] = 1 
                
            mask[i, 0:fixation_duration_discrete, :] = 1
            for j in range(nb_switches+1):
                mask[i, int(response_begin[j]):int(response_end[j]), :] = 1
        elif i == 1:
            for j in range(nb_switches+1):
                state_duration = max_state_duration
                state_durations[j] = floor(state_duration / deltaT)
                
            response_end[0] = fixation_duration_discrete + state_durations[0]
            for j in range(nb_switches):
                response_end[j+1] = response_end[j] + state_durations[j+1]
                
            response_begin = response_end - decision_duration_discrete
             
            stim_begin[0] = fixation_duration_discrete
            for j in range(nb_switches):
                stim_begin[j+1] = stim_begin[j] + state_durations[j]
            
            stim_end = stim_begin + stimulus_duration_discrete
    
            start_bump = nb_states-1
            
            inputs[i, int(stim_begin[0]):int(stim_end[0]),int(start_bump)] += input_strength * SCALE
            track_bump = start_bump
            targets[i, int(response_begin[0]):int(response_end[0]),int(track_bump)] = 1 
            #print(int(track_bump))
            for j in range(nb_switches):
                v = -1
                v_input = int((v+1)/2) # transform v into an indeces to select the correct input to light up
                track_bump += v  # to decide which output should be on
                
                if inhibition_release:
                    inputs[i, int(stim_begin[j+1]):int(stim_end[j+1]), int(nb_states + v_input)] = 0
                else:
                    inputs[i, int(stim_begin[j+1]):int(stim_end[j+1]), int(nb_states + v_input)] += input_strength * SCALE

                #print(int(track_bump))
                targets[i, int(response_begin[j+1]):int(response_end[j+1]),int(track_bump)] = 1 
                
            mask[i, 0:fixation_duration_discrete, :] = 1
            for j in range(nb_switches+1):
                mask[i, int(response_begin[j]):int(response_end[j]), :] = 1

            
            
    # Split
    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    elif fraction_validation_trials == 0.:
        return inputs_train, targets_train, mask_train
    
    
    
def moving_dictionary_bump(num_trials, nb_neurons, fraction_validation_trials=0., std=std_default,
                               kappa=4, cutoff=0,
                               stim2_duration_range=(200., 1000.),
                               stim2_max_intensity=2 * np.pi / 1000.,
                               settle_ms=50., hold_after_stim2=True):
    """
    Ring-attractor data with a velocity-integration epoch.

    Inputs (nb_neurons + 2 channels):
        [0 .. nb_neurons-1] : ring inputs (position cue), one per recurrent neuron
        [nb_neurons]        : clockwise (CW) angular-velocity input
        [nb_neurons + 1]    : counter-clockwise (CCW) angular-velocity input

    Targets / mask (nb_neurons channels):
        fixation (target 0) -> stim1 + settle (unsupervised) -> hold at cued position
        -> stim2 ON: target integrates the signed velocity -> optional final hold

    Assumes these already exist in scope, same as in `dictionary_bumps`:
        total_duration, deltaT, fixation_duration_discrete, stim1_begin, stim1_end,
        min_state_duration, max_state_duration, SCALE
    """
    nb_inputs = nb_neurons + 2
    nb_outputs = nb_neurons

    inputs = std * torch.randn((num_trials, total_duration, nb_inputs), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)

    delta_angle = 2 * np.pi / nb_neurons
    all_angles = np.arange(-np.pi, np.pi, delta_angle)
    settle_steps = max(1, int(round(settle_ms / deltaT)))

    for i in range(num_trials):

        # ---- 1) initial position cue (stim1) ----
        ind_first = np.random.randint(0, nb_neurons)
        pos0 = all_angles[ind_first]

        cue_profile = _von_mises_bump(all_angles, pos0, kappa)
        cue_profile = cue_profile / np.max(cue_profile)
        cue_profile[cue_profile < cutoff] = 0.0

        inputs[i, stim1_begin:stim1_end, :nb_neurons] += torch.from_numpy(
            np.tile(cue_profile * SCALE, (stim1_end - stim1_begin, 1))
        ).float()

        mask[i, 0:fixation_duration_discrete, :] = 1  # fixation: hold at 0

        # ---- 2) hold the cued position for a random delay ----
        state1_duration = np.random.uniform(min_state_duration, max_state_duration)
        state1_steps = max(settle_steps + 1, floor(state1_duration / deltaT))
        stim2_begin = min(stim1_end + state1_steps, total_duration - 1)

        hold1_begin = min(stim1_end + settle_steps, stim2_begin)
        if hold1_begin < stim2_begin:
            targets[i, hold1_begin:stim2_begin, :] = torch.from_numpy(cue_profile).float()
            mask[i, hold1_begin:stim2_begin, :] = 1

        # ---- 3) velocity-driven second stimulation ----
        stim2_duration = np.random.uniform(*stim2_duration_range)
        stim2_steps = max(1, floor(stim2_duration / deltaT))
        stim2_end = min(stim2_begin + stim2_steps, total_duration)

        direction = np.random.choice([-1, 1])                          # -1: CW, +1: CCW
        stim2_intensity = np.random.uniform(0., stim2_max_intensity)    # rad per ms

        vel_channel = nb_neurons if direction < 0 else nb_neurons + 1
        inputs[i, stim2_begin:stim2_end, vel_channel] = stim2_intensity * 50

        t_idx = np.arange(stim2_begin, stim2_end)
        elapsed_ms = (t_idx - stim2_begin) * deltaT
        pos_t = pos0 + direction * stim2_intensity * elapsed_ms
        pos_t = np.mod(pos_t + np.pi, 2 * np.pi) - np.pi  # wrap to [-pi, pi)

        if len(t_idx) > 0:
            moving_profile = _von_mises_bump(all_angles, pos_t, kappa)
            moving_profile = moving_profile / np.max(moving_profile)
            moving_profile[moving_profile < cutoff] = 0.0
            targets[i, stim2_begin:stim2_end, :] = torch.from_numpy(moving_profile).float()
            mask[i, stim2_begin:stim2_end, :] = 1
            pos_final = pos_t[-1]
        else:
            pos_final = pos0

        # ---- 4) hold the final integrated position ----
        if hold_after_stim2 and stim2_end < total_duration:
            final_profile = _von_mises_bump(all_angles, pos_final, kappa)
            final_profile = final_profile / np.max(final_profile)
            final_profile[final_profile < cutoff] = 0.0
            targets[i, stim2_end:total_duration, :] = torch.from_numpy(final_profile).float()
            mask[i, stim2_end:total_duration, :] = 1

    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    return inputs_train, targets_train, mask_train






def moving_max_dictionary_bump(num_trials, nb_neurons, sense='cw', fraction_validation_trials=0., std=std_default,
                               kappa=4, cutoff=0.025,
                               stim2_duration_range=(200., 1000.),
                               stim2_max_intensity=2 * np.pi / 1000.,
                               settle_ms=50., hold_after_stim2=True):
    """
    Ring-attractor data with a velocity-integration epoch.

    Inputs (nb_neurons + 2 channels):
        [0 .. nb_neurons-1] : ring inputs (position cue), one per recurrent neuron
        [nb_neurons]        : clockwise (CW) angular-velocity input
        [nb_neurons + 1]    : counter-clockwise (CCW) angular-velocity input

    Targets / mask (nb_neurons channels):
        fixation (target 0) -> stim1 + settle (unsupervised) -> hold at cued position
        -> stim2 ON: target integrates the signed velocity -> optional final hold

    Assumes these already exist in scope, same as in `dictionary_bumps`:
        total_duration, deltaT, fixation_duration_discrete, stim1_begin, stim1_end,
        min_state_duration, max_state_duration, SCALE
    """
    nb_inputs = nb_neurons + 2
    nb_outputs = nb_neurons

    inputs = std * torch.randn((num_trials, total_duration, nb_inputs), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)

    delta_angle = 2 * np.pi / nb_neurons
    all_angles = np.arange(-np.pi, np.pi, delta_angle)
    settle_steps = max(1, int(round(settle_ms / deltaT)))

    for i in range(num_trials):

        # ---- 1) initial position cue (stim1) ----
        ind_first = np.random.randint(0, nb_neurons)
        ind_first = 15
        pos0 = all_angles[ind_first]

        cue_profile = _von_mises_bump(all_angles, pos0, kappa)
        cue_profile[cue_profile < cutoff] = 0.0

        inputs[i, stim1_begin:stim1_end, :nb_neurons] += torch.from_numpy(
            np.tile(cue_profile * SCALE, (stim1_end - stim1_begin, 1))
        ).float()

        mask[i, 0:fixation_duration_discrete, :] = 1  # fixation: hold at 0

        # ---- 2) hold the cued position for a random delay ----
        state1_duration = np.random.uniform(min_state_duration, min_state_duration)
        state1_steps = max(settle_steps + 1, floor(state1_duration / deltaT))
        stim2_begin = min(stim1_end + state1_steps, total_duration - 1)

        hold1_begin = min(stim1_end + settle_steps, stim2_begin)
        if hold1_begin < stim2_begin:
            targets[i, hold1_begin:stim2_begin, :] = torch.from_numpy(cue_profile).float()
            mask[i, hold1_begin:stim2_begin, :] = 1

        # ---- 3) velocity-driven second stimulation ----
        stim2_duration = np.random.uniform(*stim2_duration_range)
        stim2_steps = max(1, floor(stim2_duration / deltaT))
        stim2_end = min(stim2_begin + stim2_steps, total_duration)

        if sense == 'cw':
            direction = 1
        else:             
            direction = -1
            
        stim2_intensity = np.random.uniform(stim2_max_intensity, stim2_max_intensity)    # rad per ms

        vel_channel = nb_neurons if direction < 0 else nb_neurons + 1
        inputs[i, stim2_begin:stim2_end, vel_channel] = stim2_intensity * 50

        t_idx = np.arange(stim2_begin, stim2_end)
        elapsed_ms = (t_idx - stim2_begin) * deltaT
        pos_t = pos0 + direction * stim2_intensity * elapsed_ms
        pos_t = np.mod(pos_t + np.pi, 2 * np.pi) - np.pi  # wrap to [-pi, pi)

        if len(t_idx) > 0:
            moving_profile = _von_mises_bump(all_angles, pos_t, kappa)
            moving_profile[moving_profile < cutoff] = 0.0
            targets[i, stim2_begin:stim2_end, :] = torch.from_numpy(moving_profile).float()
            mask[i, stim2_begin:stim2_end, :] = 1
            pos_final = pos_t[-1]
        else:
            pos_final = pos0

        # ---- 4) hold the final integrated position ----
        if hold_after_stim2 and stim2_end < total_duration:
            final_profile = _von_mises_bump(all_angles, pos_final, kappa)
            final_profile[final_profile < cutoff] = 0.0
            targets[i, stim2_end:total_duration, :] = torch.from_numpy(final_profile).float()
            mask[i, stim2_end:total_duration, :] = 1

    split_at = num_trials - int(num_trials * fraction_validation_trials)
    inputs_train, inputs_val = inputs[:split_at], inputs[split_at:]
    targets_train, targets_val = targets[:split_at], targets[split_at:]
    mask_train, mask_val = mask[:split_at], mask[split_at:]

    if fraction_validation_trials > 0:
        return inputs_train, targets_train, mask_train, inputs_val, targets_val, mask_val
    return inputs_train, targets_train, mask_train




def dictionary_bumps(num_trials, nb_neurons,kappa=4, fraction_validation_trials=0., std=std_default,\
                     fraction_catch_trials=0., extinction = True, sharp=False):
    
    nb_stim = nb_neurons
    nb_outputs = nb_neurons
    inputs = std * torch.randn((num_trials, total_duration, nb_stim), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_outputs), dtype=torch.float32)
    
    # generate ring patterns
    #kappa = 4
    #cutoff = 0.025
    delta_angle = 2*np.pi/nb_neurons
    all_angles = np.arange(-np.pi,np.pi,delta_angle)
    ring_patterns = np.zeros((nb_neurons,nb_neurons))
    for i in range(nb_neurons):
        mu = -np.pi + i*delta_angle
        profile = vonmises(all_angles,mu,kappa)
        profile = profile / np.max(profile)
        #profile[profile < cutoff] = 0.0 
        ring_patterns[:,i] = profile
        
    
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
            
            current_input = ring_patterns[:,ind_first] * SCALE
            current_input_reshaped = current_input.reshape(1, -1)
            input_array = np.tile(current_input_reshaped, (int(stim1_end-stim1_begin), 1))
            
            inputs[i, stim1_begin:stim1_end, :] += input_array
            
            
            
            current_target = ring_patterns[:,ind_first]
            current_target_reshaped = current_target.reshape(1, -1)
            target_array = np.tile(current_target_reshaped, (int(response1_end-response1_begin), 1))
            targets[i, response1_begin:response1_end,:] = torch.from_numpy(target_array)
            
            random_pert = np.random.permutation(ring_patterns[0, :])
            current_input = random_pert * SCALE
            current_input_reshaped = current_input.reshape(1, -1)
            input_array = np.tile(current_input_reshaped, (int(stim2_end-stim2_begin), 1))
            
            inputs[i, stim2_begin:stim2_end, :] += input_array
            
            target_array = np.tile(current_target_reshaped, (int(response2_end-response2_begin), 1))
            targets[i, response2_begin:response2_end,:] = torch.from_numpy(target_array)
            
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

def generate_moving_bump_data(num_trials,nb_output_neurons,kappa):
    total_duration = 100
    ind_start_decision = total_duration-50  
    nb_input_neurons = nb_output_neurons+2
    #num_trials = nb_output_neurons
    inputs = torch.zeros((num_trials, total_duration, nb_input_neurons), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_output_neurons), dtype=torch.float32)
    
    mask = torch.ones((num_trials, total_duration, nb_output_neurons), dtype=torch.float32)
    
    # define task epochs
    stim_init = 10
    first_epoch_start = 20
    second_epoch_start = 40
    third_epoch_start = 60
    fourth_epoch_start = 80

    delta_angle = 2*np.pi/nb_output_neurons
    all_angles = np.arange(-np.pi,np.pi,delta_angle)
    for i in range(num_trials):
        mu = -np.pi + i*delta_angle
        profile = vonmises(all_angles,mu,kappa)
        inputs[i,stim_init,0:nb_output_neurons] = torch.from_numpy(profile/np.max(profile))
        targets[i,stim_init:first_epoch_start,:] = torch.from_numpy(profile/np.max(profile))
        
        # first epoch
        if np.random.rand()>0.33:
            if np.random.rand()>0.5:
                inputs[i,first_epoch_start-1:second_epoch_start-1,nb_output_neurons]=1
                for j in range(20):
                    mu += delta_angle
                    #print(mu)
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,first_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
            else:

                inputs[i,first_epoch_start-1:second_epoch_start-1,nb_output_neurons+1]=1
                for j in range(20):
                    mu -= delta_angle
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,first_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
        else:
            targets[i,first_epoch_start:second_epoch_start,:] = torch.from_numpy(profile/np.max(profile))

        # second epoch
        if np.random.rand()>0.33:
            if np.random.rand()>0.5:
                #print('cw')
                inputs[i,second_epoch_start-1:third_epoch_start-1,nb_output_neurons]=1
                for j in range(20):
                    mu += delta_angle
                    #print(mu)
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,second_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
            else:
                #print('ccw')

                inputs[i,second_epoch_start-1:third_epoch_start-1,nb_output_neurons+1]=1
                for j in range(20):
                    mu -= delta_angle
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,second_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
        else:
            #print('no move')
            targets[i,second_epoch_start:third_epoch_start,:] = torch.from_numpy(profile/np.max(profile))


        # third epoch
        if np.random.rand()>0.33:
            if np.random.rand()>0.5:
                #print('cw')
                inputs[i,third_epoch_start-1:fourth_epoch_start-1,nb_output_neurons]=1
                for j in range(20):
                    mu += delta_angle
                    #print(mu)
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,third_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
            else:
                #print('ccw')

                inputs[i,third_epoch_start-1:fourth_epoch_start-1,nb_output_neurons+1]=1
                for j in range(20):
                    mu -= delta_angle
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,third_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
        else:
            #print('no move')
            targets[i,third_epoch_start:fourth_epoch_start,:] = torch.from_numpy(profile/np.max(profile))


        # fourth epoch
        if np.random.rand()>0.33:
            if np.random.rand()>0.5:
                #print('cw')
                inputs[i,fourth_epoch_start-1:total_duration-1,nb_output_neurons]=1
                for j in range(20):
                    mu += delta_angle
                    #print(mu)
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,fourth_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
            else:
                #print('ccw')

                inputs[i,fourth_epoch_start-1:total_duration-1,nb_output_neurons+1]=1
                for j in range(20):
                    mu -= delta_angle
                    profile = vonmises(all_angles,mu,kappa)
                    targets[i,fourth_epoch_start+j,:] = torch.from_numpy(profile/np.max(profile))
        else:
            #print('no move')
            targets[i,fourth_epoch_start:total_duration,:] = torch.from_numpy(profile/np.max(profile))






    return inputs, targets, mask


def generate_static_bump_data(num_trials,nb_output_neurons,kappa):
    total_duration = 100
    ind_start_decision = total_duration-50
    nb_input_neurons = nb_output_neurons
    nb_stim = nb_output_neurons
    #num_trials = nb_output_neurons
    inputs = torch.zeros((num_trials, total_duration, nb_stim), dtype=torch.float32)
    targets = torch.zeros((num_trials, total_duration, nb_output_neurons), dtype=torch.float32)
    mask = torch.zeros((num_trials, total_duration, nb_output_neurons), dtype=torch.float32)
   
    delta_angle = 2*np.pi/nb_output_neurons
    all_angles = np.arange(-np.pi,np.pi,delta_angle)
    for i in range(num_trials):
        mu = -np.pi + i*delta_angle
        profile = vonmises(all_angles,mu,kappa)
        inputs[i,10,:] = (1+ (1*(np.random.rand()-0.5)))*torch.from_numpy(profile/np.max(profile))
        targets[i,ind_start_decision:total_duration,:] = torch.from_numpy(profile/np.max(profile))
        targets[i,ind_start_decision:total_duration,:] = torch.from_numpy(profile/np.max(profile))
    mask[:,0:10,:]=1
    mask[:,ind_start_decision:total_duration,:]=1
    
    return inputs, targets, mask
    
    
    
    
    