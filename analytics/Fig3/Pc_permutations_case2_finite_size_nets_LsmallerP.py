#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  4 11:22:25 2024

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 12 22:03:34 2024

@author: dubreuil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 11 22:11:07 2024

@author: dubreuil
"""



import sys
sys.path.append('../../')

from methodsRNN import curriculum_lowrank_LDD as idm
from methodsRNN import input_dependent_transitions as idt
from methodsRNN.modules import *



# case 1 small networks

def compute_nmin_transitions_LsP_case1(P0,Pc,EPS,pne_th = 0.99,min_N=None,max_N=None,min_Nprime=None,max_Nprime=None,nb_steps_N=None,nb_steps_M=None,nb_steps_Nprime=None,nb_steps_Mprime=None,learn_dic_gate=True):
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
        g_vec = 1-(1-(M/N*Mprime/Nprime*EPS))**P
        #print(g_vec)
        g_vec = 1-np.exp(-EPS*P*(M/N)*(Mprime/Nprime))
        pne_vec = np.exp(P*(1-EPS*Mprime/Nprime)*Nprime*Pc*np.log(1-np.power(g_vec,M)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    def compute_pne_GateDic(N,M,P,Nprime,Mprime):
        g_vec = 1-(1-(M/N*Mprime/Nprime))**(EPS*P)
        #print(g_vec)
        g_vec = 1-np.exp(-EPS*P*(M/N)*(Mprime/Nprime))
        pne_vec = np.exp(EPS*P*(1-M/N)*N*Pc*np.log(1-np.power(g_vec,Mprime)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    N_scan = np.linspace(min_N, max_N,nb_steps_N,dtype=int)
    Nprime_scan = np.linspace(min_Nprime, max_Nprime,nb_steps_Nprime,dtype=int)
    foundM = np.zeros(N_scan.shape)
    foundMprime = np.zeros(Nprime_scan.shape)
    
    Ntot_previous = P0**10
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
                combined_array = binarized_ANN+binarized_DicGate + binarized_GateDic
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


# NB: in architecture 2, does not have to be taken into account...

def compute_nmin_transitions_case2(P0,pne_th = 0.99,min_N=None,max_N=None,min_Nprime=None,max_Nprime=None,nb_steps_N=None,nb_steps_M=None,nb_steps_Nprime=None,nb_steps_Mprime=None,learn_dic_gate=True):
    
    def compute_pne_ANN(N,M,P):
        g_vec = 1-(1-(M/N)**2)**P
        #print(g_vec)
        g_vec = 1-np.exp(-P*(M/N)**2)
        pne_vec = np.exp(P*(1-M/N)*N*np.log(1-np.power(g_vec,M)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    def compute_pne_GateDic(N,M,P,Nprime,Mprime):
        g_vec = 1-(1-(M/N*Mprime/Nprime))**P
        #print(g_vec)
        g_vec = 1-np.exp(-P*(M/N)*(Mprime/Nprime))
        pne_vec = np.exp(P*(1-M/N)*N*P0*np.log(1-np.power(g_vec,Mprime)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    def compute_pne_DicGate(N,M,P,Nprime,Mprime):
        g_vec = 1-(1-(M/N*Mprime/Nprime))**P
        #print(g_vec)
        g_vec = 1-np.exp(-M/N)
        pne_vec = np.exp(P**2*Nprime*np.log(1-np.power(g_vec,M)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    
    N_scan = np.linspace(min_N, max_N,nb_steps_N,dtype=int)
    Nprime_scan = np.linspace(min_Nprime, max_Nprime,nb_steps_Nprime,dtype=int)
    foundM = np.zeros(N_scan.shape)
    foundMprime = np.zeros(Nprime_scan.shape)
    
    Ntot_previous = P0**10
    Ntot_return = None
    # could be optimized by using 'while' loops and stop interactions when the smallest sufficient (Mprime,M) couple is found... though not clear what it would mean to be smallest for a couple
    for i in range(len(N_scan)):
        #print(i)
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
            pne_GateDic_array = compute_pne_GateDic(N,M_scan_array,P0,Nprime,Mprime_scan_array)
            if learn_dic_gate:
                pne_DicGate_array = compute_pne_DicGate(N,M_scan_array,P0,Nprime,Mprime_scan_array)
            
            pne_ANN_vec_reshaped = pne_ANN_vec.reshape(-1, 1)
            pne_ANN_array = np.repeat(pne_ANN_vec_reshaped,repeats=Mprime_scan.shape[0], axis=1).T

            binarized_ANN = (pne_ANN_array>pne_th).astype(int)
            binarized_GateDic = (pne_GateDic_array>pne_th).astype(int)
            if learn_dic_gate:
                binarized_DicGate = (pne_DicGate_array>pne_th).astype(int)
            
            
            if learn_dic_gate:
                combined_array = binarized_ANN+binarized_DicGate + binarized_GateDic
                ind_correct= np.where(combined_array>2)
            else:
                combined_array = binarized_ANN + binarized_GateDic
                ind_correct= np.where(combined_array>1)
            #print(ind_correct)
            if len(ind_correct[0])>0:
                Ntot = N+P0*Nprime
                if Ntot < Ntot_previous:
                    ind_correctM = ind_correct[1][0]
                    ind_correctMprime = ind_correct[0][0]
                    min_params = (N, M_scan_array[ind_correctMprime,ind_correctM], Nprime, Mprime_scan_array[ind_correctMprime,ind_correctM])
                    Ntot_previous = Ntot
                    Ntot_return = Ntot


    return Ntot_return,min_params







# ANN only

def compute_nmin_ANN(P0,pne_th = 0.99,min_N=None,max_N=None,nb_steps_N=None,nb_steps_M=None):
    
    def compute_pne_ANN(N,M,P):
        g_vec = 1-(1-(M/N)**2)**P
        #print(g_vec)
        g_vec = 1-np.exp(-P*(M/N)**2)
        pne_vec = np.exp(P*(1-M/N)*N*np.log(1-np.power(g_vec,M)))
        #print(g_vec)
        #print(pne_vec)
        return pne_vec
    
    N_scan = np.linspace(min_N, max_N,nb_steps_N,dtype=int)
    foundM = np.zeros(N_scan.shape)
    
    Ntot_previous = P0**10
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









EPS_vec = np.array([1,0.75,0.5,0.25])
for j in range(len(EPS_vec)):
    EPS = EPS_vec[j]
    #P0_vec = np.linspace(1000, 80000, 50,dtype=int)
    P0 = 1000
    pc_vec = np.logspace(np.log10(1), np.log10(10000), num=20,dtype=int)
    
    
    n_tot_vec = np.zeros(pc_vec.shape)
    n_dic_vec = np.zeros(pc_vec.shape)
    n_gate_over_pc_vec = np.zeros(pc_vec.shape)
    f_dic_vec = np.zeros(pc_vec.shape)
    f_gate_vec = np.zeros(pc_vec.shape)
    g_dic_vec = np.zeros(pc_vec.shape)
    g_gate_vec = np.zeros(pc_vec.shape)
    
    # n_tot_random_vec = np.zeros(pc_vec.shape)
    # n_dic_random_vec = np.zeros(pc_vec.shape)
    # n_gate_random_over_pc_vec = np.zeros(pc_vec.shape)
    # f_dic_random_vec = np.zeros(pc_vec.shape)
    # f_gate_random_vec = np.zeros(pc_vec.shape)
    # g_dic_random_vec = np.zeros(pc_vec.shape)
    # g_gate_random_vec = np.zeros(pc_vec.shape)
    
    
    min_N_vec = np.zeros(pc_vec.shape)
    max_N_vec = np.zeros(pc_vec.shape)
    min_Nprime_vec = np.zeros(pc_vec.shape)
    max_Nprime_vec = np.zeros(pc_vec.shape)
    
    # min_N_random_vec = np.zeros(pc_vec.shape)
    # max_N_random_vec = np.zeros(pc_vec.shape)
    # min_Nprime_random_vec = np.zeros(pc_vec.shape)
    # max_Nprime_random_vec = np.zeros(pc_vec.shape)
    
    
    min_N = 500
    max_N = 5000
    
    min_Nprime = 50
    max_Nprime = 5000
    
    # min_N_random = 50
    # max_N_random = 5000
    
    # min_Nprime_random = 50
    # max_Nprime_random = 5000
    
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
        
        # min_N_random_vec[i] = min_N_random
        # max_N_random_vec[i] = max_N_random
        # min_Nprime_random_vec[i] = min_Nprime_random
        # max_Nprime_random_vec[i] = max_Nprime_random
    
    
        Ntot,min_params =compute_nmin_transitions_LsP_case1(P0,pc,EPS,pne_th = 0.99,min_N=min_N,max_N=max_N,min_Nprime=min_Nprime,max_Nprime=max_Nprime\
            ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime)
    
        # Ntot_random,min_params_random =compute_nmin_transitions_case1(P0,pc,pne_th = 0.99,min_N=min_N,max_N=max_N,min_Nprime=min_Nprime,max_Nprime=max_Nprime\
        #     ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime,learn_dic_gate=False)
    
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
        
        # print(20*'//')
        # print('P0=',P0)
        # print('Ntot_rand=',Ntot_random)
        # print('Ndic_rand=',min_params_random[0])
        # print('Ngate_rand=',min_params_random[2])
        # print('Mdic_rand=',min_params_random[1])
        # print('Mgatedic_rand=',min_params_random[3])
        # print('bounds on parameters')
        # print('min_N=',min_N_random)
        # print('max_N=',max_N_random)
        # print('min_Nprime=',min_Nprime_random)
        # print('max_Nprime=',max_Nprime_random)
    
        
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
        
        # min_N_random = int(0.5*min_params_random[0])
        # max_N_random = int(2*min_params_random[0])
        
        # min_Nprime_random = int(10)
        # max_Nprime_random = int(3*min_params_random[2])
        
        
        # n_tot_random_vec[i]= Ntot_random
        # n_dic_random_vec[i] = min_params_random[0]
        # n_gate_random_over_pc_vec[i]=min_params_random[2]
        # f_dic_random_vec[i] = min_params_random[1]/min_params_random[0]
        # f_gate_random_vec[i] = min_params_random[3]/min_params_random[2]
        # g_dic_random_vec[i] = 1-np.exp(-P0*min_params_random[1]/min_params_random[0]*min_params_random[1]/min_params_random[0])
        # g_gate_random_vec[i] = 1-np.exp(-P0*min_params_random[1]/min_params_random[0]*min_params_random[3]/min_params_random[2])
        
        name_save = 'arrays_capacity_multiple_permutations_FSN_archi1_P0_1000_10eps'+str(int(EPS*10))+'_v0.npz'
        np.savez(name_save ,pc_vec = pc_vec, n_tot_vec=n_tot_vec, n_dic_vec=n_dic_vec,n_gate_over_pc_vec=n_gate_over_pc_vec,f_dic_vec=f_dic_vec,f_gate_vec=f_gate_vec,g_dic_vec=g_dic_vec,g_gate_vec=g_gate_vec,\
                   min_N_vec=min_N_vec,max_N_vec=max_N_vec,min_Nprime_vec=min_Nprime_vec,max_Nprime_vec=max_Nprime_vec)    
        # np.savez(name_save ,pc_vec = pc_vec, n_tot_vec=n_tot_vec, n_dic_vec=n_dic_vec,n_gate_over_pc_vec=n_gate_over_pc_vec,f_dic_vec=f_dic_vec,f_gate_vec=f_gate_vec,g_dic_vec=g_dic_vec,g_gate_vec=g_gate_vec,\
        #         n_tot_random_vec=n_tot_random_vec,n_dic_random_vec=n_dic_random_vec,n_gate_random_over_pc_vec=n_gate_random_over_pc_vec,f_dic_random_vec=f_dic_random_vec,f_gate_random_vec=f_gate_random_vec,g_dic_random_vec=g_dic_random_vec,g_gate_random_vec=g_gate_random_vec,\
        #            min_N_vec=min_N_vec,max_N_vec=max_N_vec,min_Nprime_vec=min_Nprime_vec,max_Nprime_vec=max_Nprime_vec,\
        #              min_N_random_vec=min_N_random_vec,max_N_random_vec=max_N_random_vec,min_Nprime_random_vec=min_Nprime_random_vec, max_Nprime_random_vec=max_Nprime_random_vec )    
        
        
        
        
        
        
        
        
    P0 = 100
    pc_vec = np.logspace(np.log10(1), np.log10(1000), num=20,dtype=int)
    
    
    n_tot_vec = np.zeros(pc_vec.shape)
    n_dic_vec = np.zeros(pc_vec.shape)
    n_gate_over_pc_vec = np.zeros(pc_vec.shape)
    f_dic_vec = np.zeros(pc_vec.shape)
    f_gate_vec = np.zeros(pc_vec.shape)
    g_dic_vec = np.zeros(pc_vec.shape)
    g_gate_vec = np.zeros(pc_vec.shape)
    
    # n_tot_random_vec = np.zeros(pc_vec.shape)
    # n_dic_random_vec = np.zeros(pc_vec.shape)
    # n_gate_random_over_pc_vec = np.zeros(pc_vec.shape)
    # f_dic_random_vec = np.zeros(pc_vec.shape)
    # f_gate_random_vec = np.zeros(pc_vec.shape)
    # g_dic_random_vec = np.zeros(pc_vec.shape)
    # g_gate_random_vec = np.zeros(pc_vec.shape)
    
    
    min_N_vec = np.zeros(pc_vec.shape)
    max_N_vec = np.zeros(pc_vec.shape)
    min_Nprime_vec = np.zeros(pc_vec.shape)
    max_Nprime_vec = np.zeros(pc_vec.shape)
    
    # min_N_random_vec = np.zeros(pc_vec.shape)
    # max_N_random_vec = np.zeros(pc_vec.shape)
    # min_Nprime_random_vec = np.zeros(pc_vec.shape)
    # max_Nprime_random_vec = np.zeros(pc_vec.shape)
    
    min_N = 100
    max_N = 1000
    
    min_Nprime = 5
    max_Nprime = 500
    
    # min_N_random = 50
    # max_N_random = 1000
    
    # min_Nprime_random = 10
    # max_Nprime_random = 500
    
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
        
        # min_N_random_vec[i] = min_N_random
        # max_N_random_vec[i] = max_N_random
        # min_Nprime_random_vec[i] = min_Nprime_random
        # max_Nprime_random_vec[i] = max_Nprime_random
    
    
        Ntot,min_params =compute_nmin_transitions_LsP_case1(P0,pc,EPS,pne_th = 0.99,min_N=min_N,max_N=max_N,min_Nprime=min_Nprime,max_Nprime=max_Nprime\
            ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime)
    
        # Ntot_random,min_params_random =compute_nmin_transitions_case1(P0,pc,pne_th = 0.99,min_N=min_N,max_N=max_N,min_Nprime=min_Nprime,max_Nprime=max_Nprime\
        #     ,nb_steps_N=nb_steps_N,nb_steps_M=nb_steps_M,nb_steps_Nprime=nb_steps_Nprime,nb_steps_Mprime=nb_steps_Mprime,learn_dic_gate=False)
    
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
        
        # print(20*'//')
        # print('P0=',P0)
        # print('Ntot_rand=',Ntot_random)
        # print('Ndic_rand=',min_params_random[0])
        # print('Ngate_rand=',min_params_random[2])
        # print('Mdic_rand=',min_params_random[1])
        # print('Mgatedic_rand=',min_params_random[3])
        # print('bounds on parameters')
        # print('min_N=',min_N_random)
        # print('max_N=',max_N_random)
        # print('min_Nprime=',min_Nprime_random)
        # print('max_Nprime=',max_Nprime_random)
    
        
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
        
        # min_N_random = int(0.5*min_params_random[0])
        # max_N_random = int(2*min_params_random[0])
        
        # min_Nprime_random = int(10)
        # max_Nprime_random = int(3*min_params_random[2])
        
        
        # n_tot_random_vec[i]= Ntot_random
        # n_dic_random_vec[i] = min_params_random[0]
        # n_gate_random_over_pc_vec[i]=min_params_random[2]
        # f_dic_random_vec[i] = min_params_random[1]/min_params_random[0]
        # f_gate_random_vec[i] = min_params_random[3]/min_params_random[2]
        # g_dic_random_vec[i] = 1-np.exp(-P0*min_params_random[1]/min_params_random[0]*min_params_random[1]/min_params_random[0])
        # g_gate_random_vec[i] = 1-np.exp(-P0*min_params_random[1]/min_params_random[0]*min_params_random[3]/min_params_random[2])
        
    
        name_save = 'arrays_capacity_multiple_permutations_FSN_archi1_P0_100_10eps'+str(int(EPS*10))+'_v0.npz'
        np.savez(name_save ,pc_vec = pc_vec, n_tot_vec=n_tot_vec, n_dic_vec=n_dic_vec,n_gate_over_pc_vec=n_gate_over_pc_vec,f_dic_vec=f_dic_vec,f_gate_vec=f_gate_vec,g_dic_vec=g_dic_vec,g_gate_vec=g_gate_vec,\
                   min_N_vec=min_N_vec,max_N_vec=max_N_vec,min_Nprime_vec=min_Nprime_vec,max_Nprime_vec=max_Nprime_vec)    
        
            
        
        
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    