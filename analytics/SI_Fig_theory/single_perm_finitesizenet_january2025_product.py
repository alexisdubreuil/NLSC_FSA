#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 31 14:19:43 2025

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 13 17:48:34 2025

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 10 08:56:26 2025

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep 14 17:00:12 2024

@author: dubreuil
"""

import sys
sys.path.append('../../')

from methodsRNN import curriculum_lowrank_LDD as idm
from methodsRNN import input_dependent_transitions as idt
from methodsRNN.modules import *


import warnings
warnings.filterwarnings("ignore")



import numpy as np
from scipy.special import binom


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

            if learn_dic_gate:
                pne = pne_ANN_array*pne_DicGate_array*pne_GateDic_array
            else:
                pne = pne_ANN_array*pne_GateDic_array
            
            combined_array = (pne>pne_th).astype(int)
            ind_correct= np.where(combined_array>0)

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


def compute_nmin_ANN(P0,pne_th = 0.99,min_N=None,max_N=None,nb_steps_N=None,nb_steps_M=None):
    
    def compute_pne_ANN(N,M,P):
        g_vec = 1-(1-(M/N)**2)**P
        #print(g_vec)
        g_vec = 1-np.exp(-P*(M/N)**2)
        pne_vec = np.exp(P*(1-M/N)*N*np.log(1-np.power(g_vec,M)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    N_scan = np.linspace(min_N, max_N, nb_steps_N, dtype=int)
    foundM = np.zeros(N_scan.shape)
    
    Ntot_previous = P0**2
    Ntot_return = False
    # could be optimized by using 'while' loops and stop interations when the smallest sufficient (Mprime,M) couple is found... though not clear what it would mean to be smallest for a couple
    for i in range(len(N_scan)):
        N = N_scan[i]
        
        M_scan = np.linspace(1, N/10,nb_steps_M,dtype=int)
        pne_ANN_vec = compute_pne_ANN(N,M_scan,P0)

        binarized_ANN = (pne_ANN_vec>pne_th).astype(int)
        ind_correct= np.where(binarized_ANN>0)

        #print(ind_correct)
        if len(ind_correct[0])>0:
            Ntot = N
            if Ntot < Ntot_previous:
                ind_correctM = ind_correct[0][0]
                min_params = (N, M_scan[ind_correctM])
                Ntot_previous = Ntot
                Ntot_return = Ntot
                #print(Ntot)



    
    return Ntot_return,min_params



P_vec = np.logspace(np.log10(100), np.log10(30000), num=30,dtype=int)


nb_steps_N = 150
nb_steps_M = 200

nb_steps_Nprime = 150
nb_steps_Mprime = 200


min_Ns = 10
max_Ns = 1000


min_Ns_perm = 10
max_Ns_perm = 1000
min_Nprime_perm = 10
max_Nprime_perm = 1000

# Ntot_single,min_params_single = compute_nmin_ANN(P,pne_th = 0.99,min_N=min_Ns,max_N=max_Ns\
#     ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M)
    
min_Ns_vec = np.zeros(P_vec.shape)
max_Ns_vec = np.zeros(P_vec.shape)
N_tot_vec = np.zeros(P_vec.shape)
M_tot_vec = np.zeros(P_vec.shape)

min_Ns_perm_vec = np.zeros(P_vec.shape)
max_Ns_perm_vec = np.zeros(P_vec.shape)
min_Nprime_perm_vec = np.zeros(P_vec.shape)
max_Nprime_perm_vec = np.zeros(P_vec.shape)

N_tot_perm_vec = np.zeros(P_vec.shape)
M_tot_perm_vec = np.zeros(P_vec.shape)
Nprime_tot_perm_vec = np.zeros(P_vec.shape)
Mprime_tot_perm_vec = np.zeros(P_vec.shape)    

for i in range(len(P_vec)):
    P = P_vec[i]
    
    min_Ns_vec[i] = min_Ns
    max_Ns_vec[i] = max_Ns
    
    min_Ns_perm_vec[i] = min_Ns_perm
    max_Ns_perm_vec[i] = max_Ns_perm
    
    min_Nprime_perm_vec[i] = min_Nprime_perm
    max_Nprime_perm_vec[i] = max_Nprime_perm

    start_time = time.time()
        
    Ntot,min_params = compute_nmin_ANN(P,pne_th = 0.9,min_N=min_Ns,max_N=max_Ns\
        ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M)
        
    Ntot_perm,min_params_perm =compute_nmin_transitions_case1(P,1,pne_th = 0.9,min_N=min_Ns_perm,max_N=max_Ns_perm,min_Nprime=min_Nprime_perm,max_Nprime=max_Nprime_perm\
        ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime)

        
        
    
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.6f} seconds")
    print('Ntot=',Ntot)
    print('N=',min_params[0])
    print('M=',min_params[1])
    
    min_Ns = int(min_params[0])
    max_Ns = int(min_params[0]*4)

    N_tot_vec[i] = min_params[0]
    M_tot_vec[i] = min_params[1]
    
    min_Ns_perm = int(min_params_perm[0])
    max_Ns_perm = int(min_params_perm[0]*1.2)
    
    N_tot_perm_vec[i] = min_params_perm[0]
    M_tot_perm_vec[i] = min_params_perm[1]
    
    min_Nprime_perm = int(min_params_perm[2])
    max_Nprime_perm = int(min_params_perm[2]*1.2)

    Nprime_tot_perm_vec[i] = min_params_perm[2]
    Mprime_tot_perm_vec[i] = min_params_perm[3]
    
    name_save = 'arrays_capacity_SinglePerm_Jan2025_v4_pne09_product.npz'
    np.savez(name_save, P_vec=P_vec,N_tot_vec=N_tot_vec,M_tot_vec=M_tot_vec,min_params_perm=min_params_perm,min_params=min_params, \
              min_Ns_vec=min_Ns_vec,N_tot_perm_vec=N_tot_perm_vec,M_tot_perm_vec=M_tot_perm_vec,Nprime_tot_perm_vec=Nprime_tot_perm_vec,Mprime_tot_perm_vec=Mprime_tot_perm_vec, \
              min_Ns_perm_vec=min_Ns_perm_vec,min_Nprime_perm_vec=min_Nprime_perm_vec,max_Nprime_perm_vec=max_Nprime_perm_vec,nb_steps_N =nb_steps_N,max_Ns_vec=max_Ns_vec,max_Ns_perm_vec=max_Ns_perm_vec,nb_steps_M=nb_steps_M)   
    





















# P_vec = np.logspace(np.log10(100), np.log10(30000), num=30,dtype=int)


# nb_steps_N = 150
# nb_steps_M = 200

# nb_steps_Nprime = 150
# nb_steps_Mprime = 200


# min_Ns = 10
# max_Ns = 1000


# min_Ns_perm = 10
# max_Ns_perm = 1000
# min_Nprime_perm = 10
# max_Nprime_perm = 1000

# # Ntot_single,min_params_single = compute_nmin_ANN(P,pne_th = 0.99,min_N=min_Ns,max_N=max_Ns\
# #     ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M)
    
# min_Ns_vec = np.zeros(P_vec.shape)
# max_Ns_vec = np.zeros(P_vec.shape)
# N_tot_vec = np.zeros(P_vec.shape)
# M_tot_vec = np.zeros(P_vec.shape)

# min_Ns_perm_vec = np.zeros(P_vec.shape)
# max_Ns_perm_vec = np.zeros(P_vec.shape)
# min_Nprime_perm_vec = np.zeros(P_vec.shape)
# max_Nprime_perm_vec = np.zeros(P_vec.shape)

# N_tot_perm_vec = np.zeros(P_vec.shape)
# M_tot_perm_vec = np.zeros(P_vec.shape)
# Nprime_tot_perm_vec = np.zeros(P_vec.shape)
# Mprime_tot_perm_vec = np.zeros(P_vec.shape)    

# for i in range(len(P_vec)):
#     P = P_vec[i]
    
#     min_Ns_vec[i] = min_Ns
#     max_Ns_vec[i] = max_Ns
    
#     min_Ns_perm_vec[i] = min_Ns_perm
#     max_Ns_perm_vec[i] = max_Ns_perm
    
#     min_Nprime_perm_vec[i] = min_Nprime_perm
#     max_Nprime_perm_vec[i] = max_Nprime_perm

#     start_time = time.time()

#     Ntot,min_params = compute_nmin_ANN(P,pne_th = 0.9,min_N=min_Ns,max_N=max_Ns\
#         ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M)
        
#     Ntot_perm,min_params_perm =compute_nmin_transitions_case1(P,1,pne_th = 0.9,min_N=min_Ns_perm,max_N=max_Ns_perm,min_Nprime=min_Nprime_perm,max_Nprime=max_Nprime_perm\
#         ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime,learn_dic_gate=False)

#     end_time = time.time()
#     elapsed_time = end_time - start_time
#     print(f"Elapsed time: {elapsed_time:.6f} seconds")

    
#     min_Ns = int(min_params[0])
#     max_Ns = int(min_params[0]*4)

#     N_tot_vec[i] = min_params[0]
#     M_tot_vec[i] = min_params[1]
    
#     min_Ns_perm = int(min_params_perm[0])
#     max_Ns_perm = int(min_params_perm[0]*1.5)
    
#     N_tot_perm_vec[i] = min_params_perm[0]
#     M_tot_perm_vec[i] = min_params_perm[1]
    
#     min_Nprime_perm = int(min_params_perm[2]*0.8)
#     max_Nprime_perm = int(min_params_perm[2]*1.2)

#     Nprime_tot_perm_vec[i] = min_params_perm[2]
#     Mprime_tot_perm_vec[i] = min_params_perm[3]
    
#     name_save = 'arrays_capacity_SinglePerm_Jan2025_v2_pne09_noDicGatelearning_product.npz'
#     np.savez(name_save, P_vec=P_vec,N_tot_vec=N_tot_vec,M_tot_vec=M_tot_vec,min_params_perm=min_params_perm,min_params=min_params, \
#               min_Ns_vec=min_Ns_vec,N_tot_perm_vec=N_tot_perm_vec,M_tot_perm_vec=M_tot_perm_vec,Nprime_tot_perm_vec=Nprime_tot_perm_vec,Mprime_tot_perm_vec=Mprime_tot_perm_vec, \
#               min_Ns_perm_vec=min_Ns_perm_vec,min_Nprime_perm_vec=min_Nprime_perm_vec,max_Nprime_perm_vec=max_Nprime_perm_vec,nb_steps_N =nb_steps_N,max_Ns_vec=max_Ns_vec,max_Ns_perm_vec=max_Ns_perm_vec,nb_steps_M=nb_steps_M)   
    





# P_vec = np.logspace(np.log10(100), np.log10(30000), num=30,dtype=int)

# nb_steps_N = 150
# nb_steps_M = 200

# nb_steps_Nprime = 150
# nb_steps_Mprime = 200


# min_Ns = 10
# max_Ns = 1000


# min_Ns_perm = 10
# max_Ns_perm = 1000
# min_Nprime_perm = 10
# max_Nprime_perm = 1000

# # Ntot_single,min_params_single = compute_nmin_ANN(P,pne_th = 0.99,min_N=min_Ns,max_N=max_Ns\
# #     ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M)
    
# min_Ns_vec = np.zeros(P_vec.shape)
# max_Ns_vec = np.zeros(P_vec.shape)
# N_tot_vec = np.zeros(P_vec.shape)
# M_tot_vec = np.zeros(P_vec.shape)

# min_Ns_perm_vec = np.zeros(P_vec.shape)
# max_Ns_perm_vec = np.zeros(P_vec.shape)
# min_Nprime_perm_vec = np.zeros(P_vec.shape)
# max_Nprime_perm_vec = np.zeros(P_vec.shape)

# N_tot_perm_vec = np.zeros(P_vec.shape)
# M_tot_perm_vec = np.zeros(P_vec.shape)
# Nprime_tot_perm_vec = np.zeros(P_vec.shape)
# Mprime_tot_perm_vec = np.zeros(P_vec.shape)    

# for i in range(len(P_vec)):
#     P = P_vec[i]
    
#     min_Ns_vec[i] = min_Ns
#     max_Ns_vec[i] = max_Ns
    
#     min_Ns_perm_vec[i] = min_Ns_perm
#     max_Ns_perm_vec[i] = max_Ns_perm
    
#     min_Nprime_perm_vec[i] = min_Nprime_perm
#     max_Nprime_perm_vec[i] = max_Nprime_perm

#     start_time = time.time()
        
#     Ntot,min_params = compute_nmin_ANN(P,pne_th = 0.99,min_N=min_Ns,max_N=max_Ns\
#         ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M)
        
#     Ntot_perm,min_params_perm =compute_nmin_transitions_case1(P,1,pne_th = 0.99,min_N=min_Ns_perm,max_N=max_Ns_perm,min_Nprime=min_Nprime_perm,max_Nprime=max_Nprime_perm\
#         ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime)

        
        
    
#     end_time = time.time()
#     elapsed_time = end_time - start_time
#     print(f"Elapsed time: {elapsed_time:.6f} seconds")
#     print('Ntot=',Ntot)
#     print('N=',min_params[0])
#     print('M=',min_params[1])
    
#     min_Ns = int(min_params[0])
#     max_Ns = int(min_params[0]*4)

#     N_tot_vec[i] = min_params[0]
#     M_tot_vec[i] = min_params[1]
    
#     min_Ns_perm = int(min_params_perm[0])
#     max_Ns_perm = int(min_params_perm[0]*1.5)
    
#     N_tot_perm_vec[i] = min_params_perm[0]
#     M_tot_perm_vec[i] = min_params_perm[1]
    
#     min_Nprime_perm = int(min_params_perm[2]*0.8)
#     max_Nprime_perm = int(min_params_perm[2]*1.2)

#     Nprime_tot_perm_vec[i] = min_params_perm[2]
#     Mprime_tot_perm_vec[i] = min_params_perm[3]
    
#     name_save = 'arrays_capacity_SinglePerm_Jan2025_v2_pne099_product.npz'
#     np.savez(name_save, P_vec=P_vec,N_tot_vec=N_tot_vec,M_tot_vec=M_tot_vec,min_params_perm=min_params_perm,min_params=min_params, \
#               min_Ns_vec=min_Ns_vec,N_tot_perm_vec=N_tot_perm_vec,M_tot_perm_vec=M_tot_perm_vec,Nprime_tot_perm_vec=Nprime_tot_perm_vec,Mprime_tot_perm_vec=Mprime_tot_perm_vec, \
#               min_Ns_perm_vec=min_Ns_perm_vec,min_Nprime_perm_vec=min_Nprime_perm_vec,max_Nprime_perm_vec=max_Nprime_perm_vec,nb_steps_N =nb_steps_N,max_Ns_vec=max_Ns_vec,max_Ns_perm_vec=max_Ns_perm_vec,nb_steps_M=nb_steps_M)   
    



