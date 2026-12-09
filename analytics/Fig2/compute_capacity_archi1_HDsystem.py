"""
Compute capacity for FSA implemented with P_c modulatory contextual inputs
(Fig.2g), to obtain panels of Fig.2l to model the head-direction system
"""

import warnings
warnings.filterwarnings("ignore")
import numpy as np
from math import sqrt, floor
import random
import time

"""
Subroutine performs grid search on parameters N_dic, M_dic, N_gate, M_gate
and returns the minimal number of neurons N_min = N_dic + P_c*N_gate
such that probability of no error Eq.(18) is larger than some threshold.
"""

def compute_nmin_transitions_case1(P0,Pc,pne_th = 0.99,min_N=None,max_N=None,min_Nprime=None,max_Nprime=None,nb_steps_N=None,nb_steps_M=None,nb_steps_Nprime=None,nb_steps_Mprime=None,learn_dic_gate=True):
    
"""
    :param P0: number of dictionary states P
    :param Pc: number of permutations / contextual inputs / populations of gate neurons
    :param pne_th: no error probability threshold
    :param min_N,max_N: minimal,maximal value of N (nb of dictionary neurons) for grid search
    :param min_Nprime, max_Nprime: minimal,maximal value of Ng (nb of gate neurons per population) for grid search
    :param nb_steps_N, nb_steps_Nprime : number of data points for number of neurons
    :param nb_steps_M, nb_steps_Mprime : number of data points for number of active neurons per pattern
    :param learn_dic_gate : set to True to learn both dictionary->gate and gate->dictionary connections (cf section 6.1.3, last two paragraphs )
    :return : minimal number of neurons, together with optimal values of N_dic,N_gate,M_dic,M_gate
"""    

    # proba no error for dictionary recurrent connectivity
    def compute_pne_ANN(N,M,P):
        g_vec = 1-np.exp(-P*(M/N)**2)
        pne_vec = np.exp(P*(1-M/N)*N*np.log(1-np.power(g_vec,M)))
        return pne_vec
    
    # proba no error for dictionary to gates connectivity
    def compute_pne_DicGate(N,M,P,Nprime,Mprime):
        g_vec = 1-np.exp(-P*(M/N)*(Mprime/Nprime))
        pne_vec = np.exp(P*(1-Mprime/Nprime)*Nprime*Pc*np.log(1-np.power(g_vec,M)))
        return pne_vec
    
    # proba no error for gates to dictionary connectivity
    def compute_pne_GateDic(N,M,P,Nprime,Mprime):
        g_vec = 1-np.exp(-P*(M/N)*(Mprime/Nprime))
        pne_vec = np.exp(P*(1-M/N)*N*Pc*np.log(1-np.power(g_vec,Mprime)))
        return pne_vec
    
    N_scan = np.linspace(min_N, max_N,nb_steps_N,dtype=int)
    Nprime_scan = np.linspace(min_Nprime, max_Nprime,nb_steps_Nprime,dtype=int)
    foundM = np.zeros(N_scan.shape)
    foundMprime = np.zeros(Nprime_scan.shape)
    
    Ntot_previous = P0**2
    Ntot_return = False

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
                
            if len(ind_correct[0])>0:
                Ntot = N+Pc*Nprime
                if Ntot < Ntot_previous:
                    ind_correctM = ind_correct[1][0]
                    ind_correctMprime = ind_correct[0][0]
                    min_params = (N, M_scan_array[ind_correctMprime,ind_correctM], Nprime, Mprime_scan_array[ind_correctMprime,ind_correctM])
                    Ntot_previous = Ntot
                    Ntot_return = Ntot

    return Ntot_return,min_params






"""
Iterate on increasing number of states <=> decreasing resolution
"""

P_vec = np.linspace(36, 360, num=15,dtype=int)

nb_steps_N = 200
nb_steps_M = 200

nb_steps_Nprime = 200
nb_steps_Mprime = 200

min_Ns_perm = 10
max_Ns_perm = 200

min_Nprime_perm = 5
max_Nprime_perm = 100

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
        
    Ntot_perm,min_params_perm = compute_nmin_transitions_case1(P,2,pne_th = 0.9,min_N=min_Ns_perm,max_N=max_Ns_perm,min_Nprime=min_Nprime_perm,max_Nprime=max_Nprime_perm\
        ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime)
        
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Elapsed time: {elapsed_time:.6f} seconds")
    print('N_min=',min_Ns_perm_vec[i],max_Ns_perm_vec[i])
    print('Ng=',min_params_perm[2])
    print('Ng_min=',min_Nprime_perm_vec[i],max_Nprime_perm_vec[i])
    #print('M=',min_params_perm[1])


    min_Ns_perm = int(min_params_perm[0])
    max_Ns_perm = int(min_params_perm[0]*2)
    
    N_tot_perm_vec[i] = min_params_perm[0]
    M_tot_perm_vec[i] = min_params_perm[1]
    
    min_Nprime_perm = int(min_params_perm[2])
    max_Nprime_perm = int(min_params_perm[2]*2)

    Nprime_tot_perm_vec[i] = min_params_perm[2]
    Mprime_tot_perm_vec[i] = min_params_perm[3]
    
    name_save = 'arrays_capacity_HDsystem_v1.npz'
    np.savez(name_save, P_vec=P_vec,min_params_perm=min_params_perm, \
              N_tot_perm_vec=N_tot_perm_vec,M_tot_perm_vec=M_tot_perm_vec,Nprime_tot_perm_vec=Nprime_tot_perm_vec,Mprime_tot_perm_vec=Mprime_tot_perm_vec, \
              min_Ns_perm_vec=min_Ns_perm_vec,min_Nprime_perm=min_Nprime_perm,max_Nprime_perm=max_Nprime_perm,nb_steps_N =nb_steps_N,max_Ns_perm_vec=max_Ns_perm_vec,nb_steps_M=nb_steps_M)   
    





