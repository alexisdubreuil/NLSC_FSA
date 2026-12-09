#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compute capacity for FSA implemented with modulatory contextual inputs
(Fig.2g), cf doted-dashed line, 'archi1' in Fig.2k
"""


import numpy as np
from math import sqrt, floor
import random
import time


# case 1 small networks

def compute_nmin_transitions_case1(P0,Pc,pne_th = 0.99,min_N=None,max_N=None,min_Nprime=None,max_Nprime=None,nb_steps_N=None,nb_steps_M=None,nb_steps_Nprime=None,nb_steps_Mprime=None,learn_dic_gate=True):
    print(P0,min_N,max_N,min_Nprime,max_Nprime)
    def compute_pne_ANN(N,M,P):
        g_vec = 1-(1-(M/N)**2)**P
        #print(g_vec)
        g_vec = 1-np.exp(-P*(M/N)**2)
        pne_vec = np.exp(P*(1-M/N)*N*np.log(1-np.power(g_vec,M)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    def compute_pne_DicGate(N,M,P,Nprime,Mprime):
        g_vec = 1-(1-(M/N*Mprime/Nprime))**P
        #print(g_vec)
        g_vec = 1-np.exp(-P*(M/N)*(Mprime/Nprime))
        pne_vec = np.exp(P*(1-Mprime/Nprime)*Nprime*Pc*np.log(1-np.power(g_vec,M)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    def compute_pne_GateDic(N,M,P,Nprime,Mprime):
        g_vec = 1-(1-(M/N*Mprime/Nprime))**P
        #print(g_vec)
        g_vec = 1-np.exp(-P*(M/N)*(Mprime/Nprime))
        pne_vec = np.exp(P*(1-M/N)*N*Pc*np.log(1-np.power(g_vec,Mprime)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    N_scan = np.linspace(min_N, max_N,nb_steps_N,dtype=int)
    Nprime_scan = np.linspace(min_Nprime, max_Nprime,nb_steps_Nprime,dtype=int)
    foundM = np.zeros(N_scan.shape)
    foundMprime = np.zeros(Nprime_scan.shape)
    
    Ntot_previous = P0**2
    Ntot_return = False
    # could be optimized by using 'while' loops and stop interations when the smallest sufficient (Mprime,M) couple is found... though not clear what it would mean to be smallest for a couple
    for i in range(len(N_scan)):
        for j in range(len(Nprime_scan)):
            N = N_scan[i]
            Nprime = Nprime_scan[j]
            
            M_scan = np.linspace(1, N/10,nb_steps_M,dtype=int)
            M_scan_reshaped = M_scan.reshape(-1, 1)

            Mprime_scan = np.linspace(1, 0.5*Nprime,nb_steps_Mprime,dtype=int)
            Mprime_scan_reshaped = Mprime_scan.reshape(-1, 1)

            M_scan_array = np.repeat(M_scan_reshaped.T, repeats=Mprime_scan.shape[0], axis=0)
            Mprime_scan_array = np.repeat(Mprime_scan_reshaped, repeats=M_scan.shape[0], axis=1)

            pne_ANN_vec = compute_pne_ANN(N,M_scan,P0)
            if learn_dic_gate:
                pne_DicGate_array = compute_pne_DicGate(N,M_scan_array,P0,Nprime,Mprime_scan_array)
            pne_GateDic_array = compute_pne_GateDic(N,M_scan_array,P0,Nprime,Mprime_scan_array)

            pne_ANN_vec_reshaped = pne_ANN_vec.reshape(-1, 1)
            pne_ANN_array = np.repeat(pne_ANN_vec_reshaped,repeats=Mprime_scan.shape[0], axis=1).T

            binarized_ANN = (pne_ANN_array>pne_th).astype(int)
            if learn_dic_gate:
                binarized_DicGate = (pne_DicGate_array>pne_th).astype(int)
            binarized_GateDic = (pne_GateDic_array>pne_th).astype(int)
            
            if learn_dic_gate:
                combined_array = binarized_ANN+binarized_DicGate+binarized_GateDic
                ind_correct= np.where(combined_array>2)
            else:
                combined_array = binarized_ANN + binarized_GateDic
                ind_correct= np.where(combined_array>1)
            #print(ind_correct)
            if len(ind_correct[0])>0:
                Ntot = N+Pc*Nprime
                if Ntot < Ntot_previous:
                    ind_correctM = ind_correct[1][0]
                    ind_correctMprime = ind_correct[0][0]
                    min_params = (N, M_scan_array[ind_correctMprime,ind_correctM], Nprime, Mprime_scan_array[ind_correctMprime,ind_correctM])
                    Ntot_previous = Ntot
                    Ntot_return = Ntot
                    #print(Ntot)

    return Ntot_return,min_params







P0 = 1000
pc_vec = np.logspace(np.log10(1), np.log10(10000), num=20,dtype=int)

n_tot_vec = np.zeros(pc_vec.shape)
n_dic_vec = np.zeros(pc_vec.shape)
n_gate_over_pc_vec = np.zeros(pc_vec.shape)
f_dic_vec = np.zeros(pc_vec.shape)
f_gate_vec = np.zeros(pc_vec.shape)
g_dic_vec = np.zeros(pc_vec.shape)
g_gate_vec = np.zeros(pc_vec.shape)

min_N_vec = np.zeros(pc_vec.shape)
max_N_vec = np.zeros(pc_vec.shape)
min_Nprime_vec = np.zeros(pc_vec.shape)
max_Nprime_vec = np.zeros(pc_vec.shape)

min_N = 500
max_N = 5000

min_Nprime = 500
max_Nprime = 5000

min_N_ANN = 500
max_N_ANN = 5000

nb_steps_N = 200
nb_steps_M = 100

nb_steps_Nprime = 200
nb_steps_Mprime = 100


for i in range(len(pc_vec)):
    print(i)
    pc = int(pc_vec[i])
    
    min_N_vec[i] = min_N
    max_N_vec[i] = max_N
    min_Nprime_vec[i] = min_Nprime
    max_Nprime_vec[i] = max_Nprime

    Ntot,min_params =compute_nmin_transitions_case1(P0,pc,pne_th = 0.99,min_N=min_N,max_N=max_N,min_Nprime=min_Nprime,max_Nprime=max_Nprime\
        ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime)


    print(20*'--')
    print('P0=',P0)
    print('Ntot=',Ntot)
    print('Ndic=',min_params[0])
    print('Ngate=',min_params[2])
    print('Mdic=',min_params[1])
    print('Mgatedic=',min_params[3])
    print('bounds on parameters')
    print('min_N=',min_N)
    print('max_N=',max_N)
    print('min_Nprime=',min_Nprime)
    print('max_Nprime=',max_Nprime)

    min_N = int(0.5*min_params[0])
    max_N = int(5*min_params[0])
    
    min_Nprime = int(10)
    max_Nprime = int(5*min_params[2])
        
    n_tot_vec[i]= Ntot
    n_dic_vec[i] = min_params[0]
    n_gate_over_pc_vec[i]=min_params[2]
    f_dic_vec[i] = min_params[1]/min_params[0]
    f_gate_vec[i] = min_params[3]/min_params[2]
    g_dic_vec[i] = 1-np.exp(-P0*min_params[1]/min_params[0]*min_params[1]/min_params[0])
    g_gate_vec[i] = 1-np.exp(-P0*min_params[1]/min_params[0]*min_params[3]/min_params[2])


np.savez("arrays_capacity_multiple_permutations_FSN_P0_1000_v2.npz",pc_vec = pc_vec, n_tot_vec=n_tot_vec, n_dic_vec=n_dic_vec,n_gate_over_pc_vec=n_gate_over_pc_vec,f_dic_vec=f_dic_vec,f_gate_vec=f_gate_vec,g_dic_vec=g_dic_vec,g_gate_vec=g_gate_vec,\
           min_N_vec=min_N_vec,max_N_vec=max_N_vec,min_Nprime_vec=min_Nprime_vec,max_Nprime_vec=max_Nprime_vec)    

    
    
    
    