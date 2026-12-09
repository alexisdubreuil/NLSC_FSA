"""
Building of dictionaries:
training unconstrained networks on the dictionary task (Methods 5.3.1)
"""


import sys
sys.path.append('../../')

from methodsRNN import input_dependent_transitions as idt
from methodsRNN.modules import *


support_size = 41 # number of dictionary neurons per dictionary state
nb_states_vec = np.array([20]) # number of dictionary states

nb_epochs = 500 # nb of training epochs
nb_examples = 1 # nb of trained ANN per condition


# parametrize trial epochs durations
exct = True
idt.min_state_duration = 1000
idt.average_state_duration = 1500
idt.max_state_duration = 2000
idt.decision_duration = 800
idt.setup()

noise_std = 5e-2 # magnitude of independent noises to neurons
alpha = 0.2 # discretization time step

for j in range(nb_examples):
    for k in range(len(nb_states_vec)):
        nb_states = int(nb_states_vec[k])
        hidden_size = nb_states*support_size
        
        
        # generate input/output data sets
        x_train, y_train, mask_train = x_train, y_train, mask_train = idt.train_dictionnary_data(1000, nb_states, fraction_validation_trials=0., std=0,\
     input_strength = 10, fraction_catch_trials=0.,extinction = exct,sharp=True)


        # set the read-out vectors that will stay fix throughout training 
        supports = torch.zeros(hidden_size,nb_states)
        for l in range(nb_states):
            supports[l*support_size:l*support_size+support_size,l] = 1
    
        wo0 = supports[:,0].unsqueeze_(1)
        for i in range(nb_states-1):
            wo_add = supports[:,i+1].unsqueeze_(1)
            wo0 = torch.cat((wo0,wo_add),1)
    
    
        # define network to be trained
        name_save = 'train_dictionary_sharp_ssize41_nbstates'+str(nb_states)+'_v'+str(j)            
        net = FullRankRNN(nb_states, hidden_size, nb_states, noise_std, alpha,\
                                                train_wi=False, train_wo=False,rho=0.8,\
                                              wi_init = wo0.t(), wo_init = wo0/support_size,nl='relu') 


        # train network
        train(net, x_train, y_train, mask_train, lr=1e-4, n_epochs=nb_epochs, keep_best=False, cuda=True,
                  clip_gradient=.1)
        torch.save(net.state_dict(),'../../models/SI_Fig1/'+name_save+'.pt'.format(hidden_size))







