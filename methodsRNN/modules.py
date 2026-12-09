import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt, floor
import random
import time
from methodsRNN.helpers import *

def loss_mse(output, target, mask):
    """
    Mean squared error loss
    :param output: torch tensor of shape (num_trials, num_timesteps, output_dim)
    :param target: idem
    :param mask: torch tensor of shape (num_trials, num_timesteps, 1)
    :return: float
    """
    # Compute loss for each (trial, timestep) (average accross output dimensions)
    loss_tensor = (mask * (target - output)).pow(2).mean(dim=-1)
    # Account for different number of masked values per trial
    loss_by_trial = loss_tensor.sum(dim=-1) / mask[:, :, 0].sum(dim=-1)
    return loss_by_trial.mean()


def train(net, _input, _target, _mask, n_epochs, lr=1e-2, batch_size=32, plot_learning_curve=False, plot_gradient=False,
          mask_gradients=False,clip_gradient=None, keep_best=False, cuda=False, resample=False,lambda1=None,lambda2=None,lambda3=None,lambda3bis=None,lambda4=None,
          lambda5 = None,lambda6 = None, lambda7 = None,lambda8=None,lambda_win = None,lambda_wout = None, complementary_inputs = None,save_loss = None):
    """
    Train a network
    :param net: nn.Module
    :param _input: torch tensor of shape (num_trials, num_timesteps, input_dim)
    :param _target: torch tensor of shape (num_trials, num_timesteps, output_dim)
    :param _mask: torch tensor of shape (num_trials, num_timesteps, 1)
    :param n_epochs: int
    :param lr: float, learning rate
    :param batch_size: int
    :param plot_learning_curve: bool
    :param plot_gradient: bool
    :param clip_gradient: None or float, if not None the value at which gradient norm is clipped
    :param keep_best: bool, if True, model with lower loss from training process will be kept (for this option, the
        network has to implement a method clone())
    :param resample: for SupportLowRankRNNs, set True
    :return: nothing
    """
    print("Training...")
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    num_examples = _input.shape[0]
    all_losses = []
    mean_losses = []
    if plot_gradient:
        gradient_norms = []
    
    # CUDA management
    if cuda:
        if not torch.cuda.is_available():
            print("Warning: CUDA not available on this machine, switching to CPU")
            device = torch.device('cpu')
        else:
            device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    net.to(device=device)
    input = _input.to(device=device)
    target = _target.to(device=device)
    mask = _mask.to(device=device)
    
    if complementary_inputs is not None:
        complementary_inputs = complementary_inputs.to(device=device)

    with torch.no_grad():
        initial_loss = loss_mse(net(input), target, mask)
        print("initial loss: %.3f" % (initial_loss.item()))
        if keep_best:
            best = net.clone()
            best_loss = initial_loss.item()

    for epoch in range(n_epochs):
        #print('epoch=',epoch)
        begin = time.time()
        losses = []
        for i in range(num_examples // batch_size):
            optimizer.zero_grad()
            random_batch_idx = random.sample(range(num_examples), batch_size)

            #random_batch_idx = [i]

            batch = input[random_batch_idx]
            output = net(batch)
            if lambda1 is not None: # regularize recurrent weights
                loss = loss_mse(output, target[random_batch_idx], mask[random_batch_idx]) + \
                lambda1*torch.sum(torch.abs(net.wrec))/net.wrec.shape[0]
                #print(loss_mse(output, target[random_batch_idx], mask[random_batch_idx]))
                #print(lambda1*torch.sum(torch.abs(net.wrec))/net.wrec.shape[0])
            elif lambda2 is not None: # regularize m and n
                loss = loss_mse(output, target[random_batch_idx], mask[random_batch_idx]) + \
                lambda2*(torch.sum(torch.abs(net.m))/net.m.shape[0] + torch.sum(torch.abs(net.n))/net.n.shape[0])
            elif lambda3 is not None: # regularize_thalamic neurons activity
                output,h = net.forward(batch,return_dynamics = True)
                r = net.non_linearity(h)
                r_T = r[:,:,820:]
                r_T = r
                mean_abs_rate = torch.sum(r_T**2)/r_T.shape[0]/r_T.shape[1]/r_T.shape[2]
                #mean_abs_rate = torch.sum(torch.abs(r_T))/r_T.shape[0]/r_T.shape[1]/r_T.shape[2]
                
                
                loss = loss_mse(output, target[random_batch_idx], mask[random_batch_idx]) + \
                lambda3*mean_abs_rate         
                
            elif lambda3bis is not None: # regularize_thalamic neurons activity
                output,h = net.forward(batch,return_dynamics = True)
                r = net.non_linearity(h)
                r_T = r[:,:,410:]
                #r_T = r
                #mean_abs_rate = torch.sum(r_T**2)/r_T.shape[0]/r_T.shape[1]/r_T.shape[2]
                mean_abs_rate = torch.sum(torch.abs(r_T))/r_T.shape[0]/r_T.shape[1]/r_T.shape[2]
                
                
                loss = loss_mse(output, target[random_batch_idx], mask[random_batch_idx]) + \
                lambda3bis*mean_abs_rate    
                
            elif lambda8 is not None:
                output,h = net.forward(batch,return_dynamics = True)
                r = net.non_linearity(h)
                mean_sqrd_rate = torch.sum(r**2)/r.shape[0]/r.shape[1]/r.shape[2]
                loss = loss_mse(output, target[random_batch_idx], mask[random_batch_idx]) + \
                lambda8*mean_sqrd_rate  
            else:
                loss = loss_mse(output, target[random_batch_idx], mask[random_batch_idx])
            
            
            if lambda4 is not None: # impose same states on 1->2, 2->1 task
                output,h = net.forward(batch,return_dynamics = True)
                r = net.non_linearity(h)
                
                ind_12 = torch.where(target[random_batch_idx,-1,0]==0)
                ind_21 = torch.where(target[random_batch_idx,-1,0]==1)
                
                average_r1_12 = torch.mean(r[ind_12[0],30,:],axis=0)
                average_r1_21 = torch.mean(r[ind_21[0],150,:],axis=0)
                
                average_r2_12 = torch.mean(r[ind_12[0],150,:],axis=0)
                average_r2_21 = torch.mean(r[ind_21[0],30,:],axis=0)
                
                l1 = torch.sum((average_r1_12-average_r1_21)**2)/r.shape[2]
                l2 = torch.sum((average_r2_12-average_r2_21)**2)/r.shape[2]
                l = l1+l2
                loss += lambda4*l            
            
            if lambda5 is not None: # impose same states for cw and ccw trajectories
                output,h = net.forward(complementary_inputs, return_dynamics=True)
                r = net.non_linearity(h)
                
                start_ind = 25
                
                r1_cw = torch.mean(r[0,start_ind,:],axis=0)
                r5_ccw = torch.mean(r[1,start_ind,:],axis=0)
                
                r2_cw = torch.mean(r[0,start_ind+50,:],axis=0)
                r4_ccw = torch.mean(r[1,start_ind+50,:],axis=0)
                
                r3_cw = torch.mean(r[0,start_ind+100,:],axis=0)
                r3_ccw = torch.mean(r[1,start_ind+100,:],axis=0)
                
                r4_cw = torch.mean(r[0,start_ind+150,:],axis=0)
                r2_ccw = torch.mean(r[1,start_ind+150,:],axis=0)
                
                r5_cw = torch.mean(r[0,start_ind+200,:],axis=0)
                r1_ccw = torch.mean(r[1,start_ind+200,:],axis=0)
                
                l1 = torch.sum((r1_cw-r1_ccw)**2)/r.shape[2]
                l2 = torch.sum((r2_cw-r2_ccw)**2)/r.shape[2]
                l3 = torch.sum((r3_cw-r3_ccw)**2)/r.shape[2]
                l4 = torch.sum((r4_cw-r4_ccw)**2)/r.shape[2]
                l5 = torch.sum((r5_cw-r5_ccw)**2)/r.shape[2]
                
                l = l1+l2+l3+l4+l5
                
                loss += lambda5*l       
                
            if lambda6 is not None: # impose symmetric simple dictionnary
                support_size = 41
                nb_states = 5
                wrec_diag = torch.zeros(0,device=device)
                wrec_antidiag = torch.zeros(0,device=device)
                for i in range(nb_states):
                    wrec_diag = torch.cat((wrec_diag,torch.reshape(net.wrec[(i)*support_size:(i+1)*support_size,(i)*support_size:(i+1)*support_size],(-1,))),0)
                    for j in range(nb_states):
                            if i != j:
                                wrec_antidiag = torch.cat((wrec_antidiag,torch.reshape(net.wrec[i*support_size:(i+1)*support_size,j*support_size:(j+1)*support_size],(-1,))),0)

                std_diag = torch.std((wrec_diag))/torch.mean(torch.abs(wrec_diag))
                std_antidiag = torch.std((wrec_antidiag))/torch.mean(torch.abs(wrec_antidiag))
                loss += lambda6*(std_diag+std_antidiag)
                
            if lambda7 is not None: # impose symmetric simple dictionnary
                s_tc = torch.sum(torch.abs(net.wTC))/net.wTC.shape[0]
                s_ct = torch.sum(torch.abs(net.wCT))/net.wCT.shape[0]
                loss += lambda7*(s_tc+s_ct)
                
            if lambda_win is not None:
                squared_win = torch.sum(net.wi**2)/net.wi.shape[0]/net.wi.shape[1]
                #squared_win = torch.sum(net.wi**2)
                loss += 0.5*lambda_win*(squared_win)
                
            if lambda_wout is not None:
                squared_wout = torch.sum(net.wo**2)/net.wo.shape[0]/net.wo.shape[1]
                loss += lambda_wout*(squared_wout)
                
            losses.append(loss.item())
            all_losses.append(loss.item())
            loss.backward()
            if mask_gradients:  
                net.m.grad = net.m.grad*net.m_mask
                net.n.grad = net.n.grad*net.n_mask
                net.wi.grad = net.wi.grad*net.wi_mask
                net.wo.grad = net.wo.grad*net.wo_mask
                net.unitn.grad = net.unitn.grad*net.unitn_mask
                net.unitm.grad = net.unitm.grad*net.unitm_mask
                net.unitwi.grad = net.unitwi.grad*net.unitwi_mask            
            if clip_gradient is not None:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip_gradient)
            if plot_gradient:
                tot = 0
                for param in [p for p in net.parameters() if p.requires_grad]:
                    tot += (param.grad ** 2).sum()
                gradient_norms.append(sqrt(tot))
            optimizer.step()
            # These 2 lines important to prevent memory leaks
            loss.detach_()
            output.detach_()
            if resample:
                net.resample_basis()
                
        # if keep_best and np.mean(losses) < best_loss:
        #     best = net.clone()
        #     best_loss = np.mean(losses)
        #     print("epoch %d:  loss=%.3f  (took %.2f s) *" % (epoch, np.mean(losses), time.time() - begin))
        #     #if epoch%100 == 1:
        #      #   print("epoch %d:  loss=%.3f  (took %.2f s) *" % (epoch, np.mean(losses), time.time() - begin))
        # else:
        #     print("epoch %d:  loss=%.3f  (took %.2f s) *" % (epoch, np.mean(losses), time.time() - begin))
        #    # if epoch%100 == 1:
        #        # print("epoch %d:  loss=%.3f  (took %.2f s)" % (epoch, np.mean(losses), time.time() - begin))
       
        if save_loss is not None:
            mean_losses.append(np.mean(losses))
        
    print("epoch %d:  loss=%.3f  (took %.2f s) *" % (epoch, np.mean(losses), time.time() - begin))
        # if keep_best and np.mean(losses) < best_loss:
        #     best = net.clone()
        #     best_loss = np.mean(losses)
        #     print("epoch %d:  loss=%.3f  (took %.2f s) *" % (epoch, np.mean(losses), time.time() - begin))
        # else:
        #     print("epoch %d:  loss=%.3f  (took %.2f s)" % (epoch, np.mean(losses), time.time() - begin))
        # if save_loss is not None:
        #     mean_losses.append(np.mean(losses))
            
            
    if save_loss is not None:
        #torch.save(all_losses,'../models/all_'+save_loss+'.pt')
        torch.save(mean_losses,'../models/'+save_loss+'.pt')
   
    if plot_learning_curve:
        plt.plot(all_losses)
        plt.title("Learning curve")
        plt.show()

    if plot_gradient:
        plt.plot(gradient_norms)
        plt.title("Gradient norm")
        plt.show()

    if keep_best:
        net.load_state_dict(best.state_dict())
        
    if save_loss is not None:
        torch.save(mean_losses,'../models/'+save_loss+'.pt')
    


class FullRankRNN(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wo=False, train_wrec=True, train_h0=False,
                 wi_init=None, wo_init=None, wrec_init=None, si_init=None, so_init=None,h0_init = None,nl='tanh',nl_output = False):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(FullRankRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.h0_init = h0_init
        self.nl = nl
        self.nl_output = nl_output
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()
        elif nl == 'reluSat':
            self.non_linearity = nn.Hardtanh(0, 1)

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
            #self.si.requires_grad = False
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        if not train_wo:
            #self.so.requires_grad = False
            self.wo.requires_grad = False
            self.so.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full = [None] * 2
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * \
                (-h + r.matmul(self.wrec.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            if self.nl_output:
                output[:, i, :] = self.non_linearity(r.matmul(self.wo_full))
            else:
                output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = FullRankRNN(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi, self.train_wo, self.train_wrec, self.train_h0,
                              self.wi, self.wo, self.wrec, self.si, self.so,self.h0_init,self.nl,self.nl_output)
        return new_net
    
    
    
    
# class FullRankRNNDropout(nn.Module):

#     def __init__(self, input_size, hidden_size, output_size, noise_std, alpha=0.2, rho=1,
#                  train_wi=False, train_wo=False, train_wrec=True, train_h0=False,
#                  wi_init=None, wo_init=None, wrec_init=None, si_init=None, so_init=None,h0_init = None,nl='tanh',nl_output = False):
#         """

#         :param input_size: int
#         :param hidden_size: int
#         :param output_size: int
#         :param noise_std: float
#         :param alpha: float
#         :param rho: float, std of gaussian distribution for initialization
#         :param train_wi: bool
#         :param train_wo: bool
#         :param train_wrec: bool
#         :param train_h0: bool
#         :param wi_init: torch tensor of shape (input_dim, hidden_size)
#         :param wo_init: torch tensor of shape (hidden_size, output_dim)
#         :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
#         :param si_init: input scaling, torch tensor of shape (input_dim)
#         :param so_init: output scaling, torch tensor of shape (output_dim)
#         """
#         super(FullRankRNNDropout, self).__init__()
#         self.input_size = input_size
#         self.hidden_size = hidden_size
#         self.output_size = output_size
#         self.noise_std = noise_std
#         self.alpha = alpha
#         self.rho = rho
#         self.train_wi = train_wi
#         self.train_wo = train_wo
#         self.train_wrec = train_wrec
#         self.train_h0 = train_h0
#         self.h0_init = h0_init
#         self.nl = nl
#         self.nl_output = nl_output
        
#         self.m = nn.Dropout(p=0.2)

        
        
#         if nl == 'tanh':
#             self.non_linearity = torch.tanh
#         elif nl == 'relu':
#             self.non_linearity = torch.nn.ReLU()

#         # Define parameters
#         self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
#         self.si = nn.Parameter(torch.Tensor(input_size))
#         if train_wi:
#             self.si.requires_grad = False
#         else:
#             self.wi.requires_grad = False
#             #self.si.requires_grad = False
#         self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
#         if not train_wrec:
#             self.wrec.requires_grad = False
#         self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
#         self.so = nn.Parameter(torch.Tensor(output_size))
#         if train_wo:
#             self.so.requires_grad = False
#         if not train_wo:
#             #self.so.requires_grad = False
#             self.wo.requires_grad = False
#         self.h0 = nn.Parameter(torch.Tensor(hidden_size))
#         if not train_h0:
#             self.h0.requires_grad = False

#         # Initialize parameters
#         with torch.no_grad():
#             if wi_init is None:
#                 self.wi.normal_()
#             else:
#                 self.wi.copy_(wi_init)
#             if si_init is None:
#                 self.si.set_(torch.ones_like(self.si))
#             else:
#                 self.si.copy_(si_init)
#             if wrec_init is None:
#                 self.wrec.normal_(std=rho / sqrt(hidden_size))
#             else:
#                 self.wrec.copy_(wrec_init)
#             if wo_init is None:
#                 self.wo.normal_(std=1 / sqrt(hidden_size))
#             else:
#                 self.wo.copy_(wo_init)
#             if so_init is None:
#                 self.so.set_(torch.ones_like(self.so))
#             else:
#                 self.so.copy_(so_init)
#             if h0_init is None:
#                 self.h0.zero_()
#             else:
#                 self.h0.copy_(h0_init)
                
                
#         self.wi_full, self.wo_full = [None] * 2
#         self.define_proxy_parameters()

#     def define_proxy_parameters(self):
#         self.wi_full = (self.wi.t() * self.si).t()
#         self.wo_full = self.wo * self.so

#     def forward(self, input, return_dynamics=False):
#         """
#         :param input: tensor of shape (batch_size, #timesteps, input_dimension)
#         Important: the 3 dimensions need to be present, even if they are of size 1.
#         :param return_dynamics: bool
#         :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
#                  if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
#         """
#         batch_size = input.shape[0]
#         seq_len = input.shape[1]
#         h = self.h0
#         r = self.non_linearity(h)
#         self.define_proxy_parameters()
#         noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.wrec.device)
#         output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
#         if return_dynamics:
#             trajectories = torch.zeros(batch_size, seq_len, self.hidden_size, device=self.wrec.device)

#         # simulation loop
#         for i in range(seq_len):
#             h = h + self.noise_std * noise[:, i, :] + self.alpha * \
#                 (-h + r.matmul(self.m(self.wrec).t()) + input[:, i, :].matmul(self.wi_full))
#             r = self.non_linearity(h)
#             if self.nl_output:
#                 output[:, i, :] = self.non_linearity(r.matmul(self.wo_full))
#             else:
#                 output[:, i, :] = r.matmul(self.wo_full)
#             if return_dynamics:
#                 trajectories[:, i, :] = h

#         if not return_dynamics:
#             return output
#         else:
#             return output, trajectories

#     def clone(self):
#         new_net = FullRankRNN(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
#                               self.rho, self.train_wi, self.train_wo, self.train_wrec, self.train_h0,
#                               self.wi, self.wo, self.wrec, self.si, self.so,self.h0_init,self.nl,self.nl_output)
#         return new_net
    
    
class FullRankRNNDropout(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wo=False, train_wrec=True, train_h0=False,
                 wi_init=None, wo_init=None, wrec_init=None, si_init=None, so_init=None,h0_init = None,nl='tanh',nl_output = False,p_dropout = 0.2):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(FullRankRNNDropout, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.h0_init = h0_init
        self.nl = nl
        self.nl_output = nl_output
        self.p_dropout = p_dropout
        self.m = nn.Dropout(p=self.p_dropout)

        
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
            #self.si.requires_grad = False
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        if not train_wo:
            self.so.requires_grad = False
            self.wo.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
                
        self.wi_full, self.wo_full = [None] * 2
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        #self.wi_full = (self.wi.t() * self.si).t()
        self.wi_full = self.m((self.wi.t() * self.si).t())
        self.wo_full = self.wo * self.so
        #self.wrec_full = self.wrec
        #self.wrec_full = self.m(self.wrec)

    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * \
                (-h + r.matmul(self.wrec.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            if self.nl_output:
                output[:, i, :] = self.non_linearity(r.matmul(self.wo_full))
            else:
                output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = FullRankRNNDropout(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi, self.train_wo, self.train_wrec, self.train_h0,
                              self.wi, self.wo, self.wrec, self.si, self.so,self.h0_init,self.nl,self.nl_output,self.p_dropout)
        return new_net
    
    
    
class FullRankRNN_segregated_win(nn.Module):

    def __init__(self, input_size, input_size_ctxt, hidden_size, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wi_ctxt = False, train_wo=False, train_wrec=True, train_h0=False,
                 wi_init=None,wi_ctxt_init=None, wo_init=None, wrec_init=None, si_init=None, so_init=None,h0_init = None,nl='tanh',nl_output = False):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(FullRankRNN_segregated_win, self).__init__()
        self.input_size = input_size
        self.input_size_ctxt = input_size_ctxt
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wi_ctxt = train_wi_ctxt
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.h0_init = h0_init
        self.nl = nl
        self.nl_output = nl_output
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
            #self.si.requires_grad = False
        
        self.wi_ctxt = nn.Parameter(torch.Tensor(input_size_ctxt, hidden_size))
        if not train_wi_ctxt:
            self.wi_ctxt.requires_grad = False
            
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        if not train_wo:
            #self.so.requires_grad = False
            self.wo.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if wi_ctxt_init is None:
                self.wi_ctxt.normal_()
            else:
                self.wi_ctxt.copy_(wi_ctxt_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full = [None] * 2
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wi_full = torch.cat(((self.wi.t() * self.si).t(),self.wi_ctxt),axis=0)
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * \
                (-h + r.matmul(self.wrec.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            if self.nl_output:
                output[:, i, :] = self.non_linearity(r.matmul(self.wo_full))
            else:
                output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = FullRankRNN_segregated_win(self.input_size,self.input_size_ctxt, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi, self.train_wi_ctxt, self.train_wo, self.train_wrec, self.train_h0,
                              self.wi, self.wi_ctxt, self.wo, self.wrec, self.si, self.so,self.h0_init,self.nl,self.nl_output)
        return new_net
    
    
    
    
    
    
class TrainDictionary(nn.Module):

    def __init__(self, input_size, hidden_size, state_size, output_size, noise_std, alpha=0.2,
                 train_wi=False, train_wo=False, train_h0=False,
                 wi_init=None, wo_init=None, wE_init=None, wI_init = None, si_init=None, so_init=None,h0_init = None,nl='relu'):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(TrainDictionary, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.state_size = state_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_h0 = train_h0
        self.h0_init = h0_init
        self.nl = nl
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        self.wE = nn.Parameter(torch.Tensor(1))
        self.wI = nn.Parameter(torch.Tensor(1))
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        if not train_wo:
            self.wo.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wE_init is None:
                self.wE.set_(torch.ones_like(self.wE)/hidden_size)
            else:
                self.wE.copy_(wE_init)
            if wI_init is None:
                self.wI.set_(torch.ones_like(self.wI)/hidden_size)
            else:
                self.wI.copy_(wI_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full, self.wrec_full = [None] * 3
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so
        nb_states = int(self.hidden_size/self.state_size)
        self.wrec_full = -self.wI*torch.ones((self.hidden_size,self.hidden_size),device=self.wE.device)
        for i in range(nb_states):
            ind_start = i*self.state_size
            ind_stop = ind_start+self.state_size
            self.wrec_full[ind_start:ind_stop,ind_start:ind_stop] = self.wE
            
    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.wrec_full.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec_full.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size, device=self.wrec_full.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * \
                (-h + r.matmul(self.wrec_full.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = TrainDictionary(self.input_size, self.hidden_size, self.state_size, self.output_size, self.noise_std, self.alpha,
                              self.train_wi, self.train_wo, self.train_h0,
                              self.wi, self.wo, self.wE, self.wI, self.si, self.so,self.h0_init,self.nl)
        return new_net



class TrainGates(nn.Module):

    def __init__(self, input_size, input_gate_size, hidden_size, gate_size, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wi_gate = False, train_wo=False, train_wrec=False, train_h0=False, train_wTC = True, train_wCT = True,
                 wi_init=None, wi_gate_init=None, wo_init=None, wrec_init=None, wTC_init = None,wCT_init = None,
                 si_init=None,si_gate_init=None, so_init=None,h0_init = None,nl='tanh',tau_gates=1):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(TrainGates, self).__init__()
        self.input_size = input_size
        self.input_gate_size = input_gate_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.gate_size = gate_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wi_gate = train_wi_gate
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_wTC = train_wTC
        self.train_wCT = train_wCT
        self.h0_init = h0_init
        self.nl = nl
        self.tau_gates = tau_gates
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
            
        self.wi_gate = nn.Parameter(torch.Tensor(input_gate_size, gate_size))
        self.si_gate = nn.Parameter(torch.Tensor(input_gate_size))
        if train_wi_gate:
            self.si_gate.requires_grad = False
        else:
            self.wi_gate.requires_grad = False
            
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
            
        self.wTC = nn.Parameter(torch.Tensor(gate_size, hidden_size))
        if not train_wTC:
            self.wTC.requires_grad = False
            
        self.wCT = nn.Parameter(torch.Tensor(hidden_size, gate_size))
        if not train_wCT:
            self.wCT.requires_grad = False
            
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        if not train_wo:
            self.wo.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size+gate_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wi_gate_init is None:
                self.wi_gate.normal_()
            else: 
                self.wi_gate.copy_(wi_gate_init)
            if si_gate_init is None:
                self.si_gate.set_(torch.ones_like(self.si_gate))
            else: 
                self.si_gate.copy_(si_gate_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            if wTC_init is None:
                self.wTC.normal_(std=rho / hidden_size)
            else:
                self.wTC.copy_(wTC_init)
            if wCT_init is None:
                self.wCT.normal_(std=rho / gate_size)
            else:
                self.wCT.copy_(wCT_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full, self.wrec_full,self.alpha_vec = [None] * 4
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        wiC = (self.wi.t() * self.si).t()
        wiC_cat = torch.cat((wiC,torch.zeros((self.input_gate_size,self.hidden_size), device=self.wrec.device)),0)
        wiT = (self.wi_gate.t() * self.si_gate).t()
        wiT_cat= torch.cat((torch.zeros((self.input_size,self.gate_size), device=self.wrec.device),wiT))
        self.wi_full = torch.cat((wiC_cat,wiT_cat),1)
        
        woC = self.wo * self.so
        woT = torch.zeros((self.gate_size,self.output_size), device=self.wrec.device)
        self.wo_full = torch.cat((woC,woT),0)
        
        M1 = torch.cat((self.wrec,self.wTC),0)
        M2 = torch.cat((self.wCT,torch.zeros(self.gate_size,self.gate_size, device=self.wrec.device)),0)
        self.wrec_full = torch.cat((M1,M2),1)
        
        self.alpha_vec = self.alpha*torch.ones(self.hidden_size+self.gate_size, device=self.wi.device)
        self.alpha_vec[self.hidden_size:] *= 1/self.tau_gates
        
    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size+self.gate_size, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size+self.gate_size, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha_vec * \
                (-h + r.matmul(self.wrec_full.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = TrainGates(self.input_size, self.input_gate_size, self.hidden_size, self.gate_size, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi,self.train_wi_gate, self.train_wo, self.train_wrec, self.train_h0, self.train_wTC, self.train_wCT,
                              self.wi, self.wi_gate, self.wo, self.wrec, self.wTC, self.wCT, self.si, self.si_gate, self.so,self.h0_init,self.nl,self.tau_gates)
        return new_net




class TrainGatesBis(nn.Module):

    def __init__(self, input_size, input_gate_size, hidden_size, gate_size, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wi_gate = False, train_wo=False, train_wrec=False, train_h0=False, train_wTC = True, train_wCT = True,
                 wi_init=None, wi_gate_init=None, wo_init=None, wrec_init=None, wTC_init = None,wCT_init = None,
                 si_init=None,si_gate_init=None, so_init=None,h0_init = None,nl='tanh',tau_gates=1):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(TrainGatesBis, self).__init__()
        self.input_size = input_size
        self.input_gate_size = input_gate_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.gate_size = gate_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wi_gate = train_wi_gate
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_wTC = train_wTC
        self.train_wCT = train_wCT
        self.h0_init = h0_init
        self.nl = nl
        self.tau_gates = tau_gates
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        self.si.requires_grad = False
        self.wi.requires_grad = False
        self.wi_gate = nn.Parameter(torch.Tensor(input_gate_size, gate_size))
        self.si_gate = nn.Parameter(torch.Tensor(input_gate_size))
        if train_wi_gate:
            self.si_gate.requires_grad = False
        else:
            self.wi_gate.requires_grad = False
            
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
            
        self.wTC = nn.Parameter(torch.Tensor(gate_size, hidden_size))
        if not train_wTC:
            self.wTC.requires_grad = False
            
        self.wCT = nn.Parameter(torch.Tensor(hidden_size, gate_size))
        if not train_wCT:
            self.wCT.requires_grad = False
            
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        
        self.so.requires_grad = False
        self.wo.requires_grad = False
        
        self.h0 = nn.Parameter(torch.Tensor(hidden_size+gate_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wi_gate_init is None:
                self.wi_gate.normal_()
            else: 
                self.wi_gate.copy_(wi_gate_init)
            if si_gate_init is None:
                self.si_gate.set_(torch.ones_like(self.si_gate))
            else: 
                self.si_gate.copy_(si_gate_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            if wTC_init is None:
                self.wTC.normal_(std=rho / hidden_size)
            else:
                self.wTC.copy_(wTC_init)
            if wCT_init is None:
                self.wCT.normal_(std=rho / gate_size)
            else:
                self.wCT.copy_(wCT_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full, self.wrec_full,self.alpha_vec = [None] * 4
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        wiC = (self.wi.t() * self.si).t()
        wiC_cat = torch.cat((wiC,torch.zeros((self.input_gate_size,self.hidden_size), device=self.wrec.device)),0)
        wiT = (self.wi_gate.t() * self.si_gate).t()
        wiT_cat= torch.cat((torch.zeros((self.input_size,self.gate_size), device=self.wrec.device),wiT))
        self.wi_full = torch.cat((wiC_cat,wiT_cat),1)
        
        woC = self.wo * self.so
        woT = torch.zeros((self.gate_size,self.output_size), device=self.wrec.device)
        self.wo_full = torch.cat((woC,woT),0)
        
        M1 = torch.cat((self.wrec,self.wTC),0)
        M2 = torch.cat((self.wCT,torch.zeros(self.gate_size,self.gate_size, device=self.wrec.device)),0)
        self.wrec_full = torch.cat((M1,M2),1)
        
        self.alpha_vec = self.alpha*torch.ones(self.hidden_size+self.gate_size, device=self.wi.device)
        self.alpha_vec[self.hidden_size:] *= 1/self.tau_gates
        
    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size+self.gate_size, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size+self.gate_size, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha_vec * \
                (-h + r.matmul(self.wrec_full.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = TrainGatesBis(self.input_size, self.input_gate_size, self.hidden_size, self.gate_size, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi,self.train_wi_gate, self.train_wo, self.train_wrec, self.train_h0, self.train_wTC, self.train_wCT,
                              self.wi, self.wi_gate, self.wo, self.wrec, self.wTC, self.wCT, self.si, self.si_gate, self.so,self.h0_init,self.nl,self.tau_gates)
        return new_net







class TrainGatesBisBis(nn.Module):

    def __init__(self, input_size, input_gate_size, hidden_size, gate_size, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wi_gate = False, train_wo=False, train_wrec=False, train_h0=False, train_wTC = True, train_wCT = True,
                 wi_init=None, wi_gate_init=None, wo_init=None, wrec_init=None, wTC_init = None,wCT_init = None,
                 si_init=None,si_gate_init=None, so_init=None,h0_init = None,nl='tanh',tau_gates=1):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(TrainGatesBisBis, self).__init__()
        self.input_size = input_size
        self.input_gate_size = input_gate_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.gate_size = gate_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wi_gate = train_wi_gate
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_wTC = train_wTC
        self.train_wCT = train_wCT
        self.h0_init = h0_init
        self.nl = nl
        self.tau_gates = tau_gates
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()
        elif nl == 'reluSat':
            self.non_linearity = nn.Hardtanh(0, 1)

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        self.si.requires_grad = False
        self.wi.requires_grad = False
        self.wi_gate = nn.Parameter(torch.Tensor(input_gate_size, gate_size))
        self.si_gate = nn.Parameter(torch.Tensor(input_gate_size))
        self.si_gate.requires_grad = False

        if train_wi_gate:
            self.si_gate.requires_grad = False
        else:
            self.wi_gate.requires_grad = False
            
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
            
        self.wTC = nn.Parameter(torch.Tensor(gate_size, hidden_size))
        if not train_wTC:
            self.wTC.requires_grad = False
            
        self.wCT = nn.Parameter(torch.Tensor(hidden_size, gate_size))
        if not train_wCT:
            self.wCT.requires_grad = False
            
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        
        self.so.requires_grad = False
        self.wo.requires_grad = False
        
        self.h0 = nn.Parameter(torch.Tensor(hidden_size+gate_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wi_gate_init is None:
                self.wi_gate.normal_()
            else: 
                self.wi_gate.copy_(wi_gate_init)
            if si_gate_init is None:
                self.si_gate.set_(torch.ones_like(self.si_gate))
            else: 
                self.si_gate.copy_(si_gate_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            if wTC_init is None:
                self.wTC.normal_(std=rho / hidden_size)
            else:
                self.wTC.copy_(wTC_init)
            if wCT_init is None:
                self.wCT.normal_(std=rho / gate_size)
            else:
                self.wCT.copy_(wCT_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full, self.wrec_full,self.alpha_vec = [None] * 4
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        wiC = (self.wi.t() * self.si).t()
        wiC_cat = torch.cat((wiC,torch.zeros((self.input_gate_size,self.hidden_size), device=self.wrec.device)),0)
        wiT = (self.wi_gate.t() * self.si_gate).t()
        wiT_cat= torch.cat((torch.zeros((self.input_size,self.gate_size), device=self.wrec.device),wiT))
        self.wi_full = torch.cat((wiC_cat,wiT_cat),1)
        
        woC = self.wo * self.so
        woT = torch.zeros((self.gate_size,self.output_size), device=self.wrec.device)
        #woT[:,-1] = 20/self.gate_size
        
        self.wo_full = torch.cat((woC,woT),0)
        
        M1 = torch.cat((self.wrec,self.wTC),0)
        M2 = torch.cat((self.wCT,torch.zeros(self.gate_size,self.gate_size, device=self.wrec.device)),0)
        self.wrec_full = torch.cat((M1,M2),1)
        
        self.alpha_vec = self.alpha*torch.ones(self.hidden_size+self.gate_size, device=self.wi.device)
        self.alpha_vec[self.hidden_size:] *= 1/self.tau_gates
        
    def forward(self, input, return_dynamics=False,h0_f_init=None):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        if h0_f_init is not None:
            h = h0_f_init
        else:
            h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size+self.gate_size, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size+self.gate_size, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha_vec * \
                (-h + r.matmul(self.wrec_full.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = TrainGatesBisBis(self.input_size, self.input_gate_size, self.hidden_size, self.gate_size, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi,self.train_wi_gate, self.train_wo, self.train_wrec, self.train_h0, self.train_wTC, self.train_wCT,
                              self.wi, self.wi_gate, self.wo, self.wrec, self.wTC, self.wCT, self.si, self.si_gate, self.so,self.h0_init,self.nl,self.tau_gates)
        return new_net


class TrainGatesBisBisRec(nn.Module):

    def __init__(self, input_size, input_gate_size, hidden_size, gate_size, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wi_gate = False, train_wo=False, train_wrec=False, train_h0=False, train_wTC = True, train_wCT = True, train_wTT = True,
                 wi_init=None, wi_gate_init=None, wo_init=None, wrec_init=None, wTC_init = None,wCT_init = None, wTT_init = None,
                 si_init=None,si_gate_init=None, so_init=None,h0_init = None,nl='tanh',tau_gates=1):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(TrainGatesBisBisRec, self).__init__()
        self.input_size = input_size
        self.input_gate_size = input_gate_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.gate_size = gate_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wi_gate = train_wi_gate
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_wTC = train_wTC
        self.train_wCT = train_wCT
        self.train_wTT = train_wTT
        self.h0_init = h0_init
        self.nl = nl
        self.tau_gates = tau_gates
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()
        elif nl == 'reluSat':
            self.non_linearity = nn.Hardtanh(0, 1)

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
            
        self.wi_gate = nn.Parameter(torch.Tensor(input_gate_size, gate_size))
        self.si_gate = nn.Parameter(torch.Tensor(input_gate_size))
        if train_wi_gate:
            self.si_gate.requires_grad = False
        else:
            self.wi_gate.requires_grad = False
            
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
            
        self.wTC = nn.Parameter(torch.Tensor(gate_size, hidden_size))
        if not train_wTC:
            self.wTC.requires_grad = False
            
        self.wCT = nn.Parameter(torch.Tensor(hidden_size, gate_size))
        if not train_wCT:
            self.wCT.requires_grad = False
            
        self.wTT = nn.Parameter(torch.Tensor(gate_size, gate_size))
        if not train_wTT:
            self.wTT.requires_grad = False
            
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        else:
            self.wo.requires_grad = False
        
        # self.so.requires_grad = False
        # self.wo.requires_grad = False
        
        self.h0 = nn.Parameter(torch.Tensor(hidden_size+gate_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wi_gate_init is None:
                self.wi_gate.normal_()
            else: 
                self.wi_gate.copy_(wi_gate_init)
            if si_gate_init is None:
                self.si_gate.set_(torch.ones_like(self.si_gate))
            else: 
                self.si_gate.copy_(si_gate_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            if wTC_init is None:
                self.wTC.normal_(std=rho / hidden_size)
            else:
                self.wTC.copy_(wTC_init)
            if wCT_init is None:
                self.wCT.normal_(std=rho / gate_size)
            else:
                self.wCT.copy_(wCT_init)
            if wTT_init is None:
                self.wTT.normal_(std=rho / gate_size)
            else:
                self.wTT.copy_(wTT_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full, self.wrec_full,self.alpha_vec = [None] * 4
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        wiC = (self.wi.t() * self.si).t()
        wiC_cat = torch.cat((wiC,torch.zeros((self.input_gate_size,self.hidden_size), device=self.wrec.device)),0)
        wiT = (self.wi_gate.t() * self.si_gate).t()
        wiT_cat= torch.cat((torch.zeros((self.input_size,self.gate_size), device=self.wrec.device),wiT))
        self.wi_full = torch.cat((wiC_cat,wiT_cat),1)
        
        woC = self.wo * self.so
        woT = torch.zeros((self.gate_size,self.output_size), device=self.wrec.device)
        #woT[:,-1] = 20/self.gate_size
        
        self.wo_full = torch.cat((woC,woT),0)
        
        M1 = torch.cat((self.wrec,self.wTC),0)
        M2 = torch.cat((self.wCT,self.wTT),0)
        self.wrec_full = torch.cat((M1,M2),1)
        
        self.alpha_vec = self.alpha*torch.ones(self.hidden_size+self.gate_size, device=self.wi.device)
        self.alpha_vec[self.hidden_size:] *= 1/self.tau_gates
        
    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size+self.gate_size, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size+self.gate_size, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha_vec * \
                (-h + r.matmul(self.wrec_full.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = TrainGatesBisBisRec(self.input_size, self.input_gate_size, self.hidden_size, self.gate_size, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi,self.train_wi_gate, self.train_wo, self.train_wrec, self.train_h0, self.train_wTC, self.train_wCT, self.train_wTT,
                              self.wi, self.wi_gate, self.wo, self.wrec, self.wTC, self.wCT, self.wTT, self.si, self.si_gate, self.so,self.h0_init,self.nl,self.tau_gates)
        return new_net




class EmbededNet(nn.Module):
    def __init__(self, input_size, hidden_size, hidden_size_added, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wo=False, train_wrec=False, train_h0=False,train_wTT = True, train_wTC = True, train_wCT = True,
                 wi_init=None, wrec_init=None, wo_init=None, wTT_init=None, wTC_init = None,wCT_init = None,
                 si_init=None, so_init=None,h0_init = None,nl='tanh',tau_gates=1):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(EmbededNet, self).__init__()
        self.input_size = input_size
        self.hidden_size_added = hidden_size_added
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_wTT = train_wTT
        self.train_wTC = train_wTC
        self.train_wCT = train_wCT
        self.h0_init = h0_init
        self.nl = nl
        self.tau_gates = tau_gates
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size+hidden_size_added))
        self.si = nn.Parameter(torch.Tensor(input_size))
        self.si.requires_grad = False
        self.wi.requires_grad = False
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
            
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
            
        self.wTT = nn.Parameter(torch.Tensor(hidden_size_added, hidden_size_added))
        if not train_wTT:
            self.wTT.requires_grad = False 
        
        self.wTC = nn.Parameter(torch.Tensor(hidden_size_added, hidden_size))
        if not train_wTC:
            self.wTC.requires_grad = False
            
        self.wCT = nn.Parameter(torch.Tensor(hidden_size, hidden_size_added))
        if not train_wCT:
            self.wCT.requires_grad = False
        
        self.wo = nn.Parameter(torch.Tensor(hidden_size+hidden_size_added, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        
        if train_wo:
            self.so.requires_grad = False
        else:
            self.wo.requires_grad = False
        
        self.h0 = nn.Parameter(torch.Tensor(hidden_size+hidden_size_added))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            
            if wTT_init is None:
                self.wTT.normal_(std=rho / sqrt(hidden_size_added))
            else:
                self.wTT.copy_(wTT_init)
            if wTC_init is None:
                self.wTC.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wTC.copy_(wTC_init)
            if wCT_init is None:
                self.wCT.normal_(std=rho / sqrt(hidden_size_added)) 
            else:
                self.wCT.copy_(wCT_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full, self.wrec_full,self.alpha_vec = [None] * 4
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so
        
        
        M1 = torch.cat((self.wrec,self.wTC),0)
        M2 = torch.cat((self.wCT,self.wTT),0)
        self.wrec_full = torch.cat((M1,M2),1)
        
        self.alpha_vec = self.alpha*torch.ones(self.hidden_size+self.hidden_size_added, device=self.wi.device)
        self.alpha_vec[self.hidden_size:] *= 1/self.tau_gates
        
    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size+self.hidden_size_added, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size+self.hidden_size_added, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha_vec * \
                (-h + r.matmul(self.wrec_full.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = EmbededNet(self.input_size, self.hidden_size, self.hidden_size_added, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi, self.train_wo, self.train_wrec, self.train_h0,self.train_wTT, self.train_wTC, self.train_wCT,
                              self.wi, self.wrec, self.wo, self.wTT, self.wTC, self.wCT, self.si, self.so,self.h0_init,self.nl,self.tau_gates)
        return new_net









class FullRankRNN_tauMS(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha=0.2, rho=1,
                 train_wi=False, train_wo=False, train_wrec=True, train_h0=False,
                 wi_init=None, wo_init=None, wrec_init=None, si_init=None, so_init=None,
                 h0_init = None,nl='tanh',tau_MS=1,N_MS=0):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of gaussian distribution for initialization
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param wrec_init: torch tensor of shape (hidden_size, hidden_size)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        """
        super(FullRankRNN_tauMS, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.h0_init = h0_init
        self.nl = nl
        self.tau_MS = tau_MS
        self.N_MS = N_MS
        
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        self.wrec = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_wrec:
            self.wrec.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        if not train_wo:
            self.wo.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wrec_init is None:
                self.wrec.normal_(std=rho / sqrt(hidden_size))
            else:
                self.wrec.copy_(wrec_init)
            if wo_init is None:
                self.wo.normal_(std=1 / sqrt(hidden_size))
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
                
        self.wi_full, self.wo_full = [None] * 2
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so
        self.alpha_vec = self.alpha*torch.ones(self.hidden_size, device=self.wi.device)
        self.alpha_vec[self.hidden_size-self.N_MS:] *= 1/self.tau_MS

    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: bool
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.wrec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.wrec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size, device=self.wrec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha_vec * \
                (-h + r.matmul(self.wrec.t()) + input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = FullRankRNN_tauMS(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                              self.rho, self.train_wi, self.train_wo, self.train_wrec, self.train_h0,
                              self.wi, self.wo, self.wrec, self.si, self.so,self.h0_init,self.nl,self.tau_MS,self.N_MS)
        return new_net


class LowRankRNN(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, rho=0., rank=1,
                 train_wi=False, train_wo=False, train_wrec=True, train_h0=False, train_si=True, train_so=True,
                 wi_init=None, wo_init=None, m_init=None, n_init=None, si_init=None, so_init=None, h0_init=None):
        """
        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of quenched noise matrix
        :param rank: int
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param train_si: bool (can't be True if train_wi is already True)
        :param train_so: bool (can't be True if train_wo is already True)
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param m_init: torch tensor of shape (hidden_size, rank)
        :param n_init: torch tensor of shape (hidden_size, rank)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        :param h0_init: torch tensor of shape (hidden_size)
        """
        super(LowRankRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.rank = rank
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_si = train_si
        self.train_so = train_so
        self.non_linearity = torch.tanh

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        if not train_si:
            self.si.requires_grad = False

        self.m = nn.Parameter(torch.Tensor(hidden_size, rank))
        self.n = nn.Parameter(torch.Tensor(hidden_size, rank))
        if not train_wrec:
            self.m.requires_grad = False
            self.n.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        else:
            self.wo.requires_grad = False
        if not train_so:
            self.so.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False
        self.rec_noise = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.rec_noise.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if self.rho > 0:
                self.rec_noise.normal_(std=self.rho / sqrt(hidden_size))
            else:
                self.rec_noise.zero_()
            if m_init is None:
                self.m.normal_(std=1 / sqrt(hidden_size))
            else:
                self.m.copy_(m_init)
            if n_init is None:
                self.n.normal_(std=1 / sqrt(hidden_size))
            else:
                self.n.copy_(n_init)
            if wo_init is None:
                self.wo.normal_(std=2 / hidden_size)
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
        self.wrec, self.wi_full, self.wo_full = [None] * 3
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wrec = self.m.matmul(self.n.t()) + self.rec_noise
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False,h0_f_init=None):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: boolean
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        if h0_f_init is not None:
            h = h0_f_init
        else:
            h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len+1, self.hidden_size, device=self.m.device)
            trajectories[:, 0, :] = h

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.wrec.t()) +
                                                                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i+1, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = LowRankRNN(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                             self.rho, self.rank, self.train_wi, self.train_wo, self.train_wrec, self.train_h0,
                             self.train_si, self.train_so, self.wi, self.wo, self.m, self.n, self.si, self.so)
        new_net.rec_noise.copy_(self.rec_noise)  # in case correlations with the noise were relevant
        new_net.define_proxy_parameters()
        return new_net

    def resample_connectivity_noise(self):
        self.rec_noise.normal_(std=self.rho / sqrt(self.hidden_size))
        self.define_proxy_parameters()

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()

    def svd_reparametrization(self):
        """
        Orthogonalize m and n via SVD
        """
        with torch.no_grad():
            structure = (self.m @ self.n.t()).numpy()
            m, s, n = np.linalg.svd(structure, full_matrices=False)
            m, s, n = m[:, :self.rank], s[:self.rank], n[:self.rank, :]
            self.m.set_(torch.from_numpy(m * np.sqrt(s)))
            self.n.set_(torch.from_numpy(n.transpose() * np.sqrt(s)))
            self.define_proxy_parameters()


class ControlLoop(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, transfer_function_X = 'tanh',
                  train_w_chaos = False, train_wo = False,  train_wi=False, train_m = True, train_n = True,
                 w_chaos_init = None, wo_init = None, wi_init = None,  m_init=None,  n_init=None, h0_init_mode='zeros'):
        """
        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param m_init: torch tensor of shape (hidden_size, rank)
        :param n_init: torch tensor of shape (hidden_size, rank)
        """
        super(ControlLoop, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_w_chaos = train_w_chaos
        self.train_m = train_m
        self.train_n = train_n
        self.h0_init_mode = h0_init_mode
        self.transfer_function_X = transfer_function_X
                
       
        self.non_linearity = torch.tanh
       # to be written properly so as to control only the X transfer function
        if self.transfer_function_X == 'tanh':
            self.non_linearity_X = torch.tanh
        elif self.transfer_function_X == 'ReLU':
            self.non_linearity_X = torch.nn.ReLU()
        elif self.transfer_function_X == 'SoftPlus':
            self.non_linearity_X = torch.nn.Softplus()
        

        # Define parameters
        self.w_chaos = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        if not train_w_chaos:
            self.w_chaos.requires_grad = False
        
        self.wi = nn.Parameter(torch.Tensor(input_size, input_size))
        if not train_wi:
            self.wi.requires_grad = False

        self.m = nn.Parameter(torch.Tensor(hidden_size, input_size))
        if not train_m:
            self.m.requires_grad = False
            
        self.n = nn.Parameter(torch.Tensor(hidden_size, input_size))
        if not train_n:
            self.n.requires_grad = False

        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        if not train_wo:
            self.wo.requires_grad = False
            
        if self.h0_init_mode =='zeros' or self.h0_init_mode == 'random':
            self.h0 = nn.Parameter(torch.Tensor(hidden_size+1))
            
        # Initialize parameters
        with torch.no_grad():
            if w_chaos_init is None:
                self.w_chaos.normal_(std=1 / sqrt(hidden_size))
            else:
                self.w_chaos.copy_(w_chaos_init)
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
                
            if m_init is None:
                self.m.normal_(std=1 / sqrt(hidden_size))
            else:
                self.m.copy_(m_init)
            if n_init is None:
                self.n.normal_(std=1 / sqrt(hidden_size))
            else:
                self.n.copy_(n_init)
            if wo_init is None:
                self.wo.normal_(std=2 / hidden_size)
            else:
                self.wo.copy_(wo_init)
            #if h0_init_mode =='zeros':
              #  self.h0.zero_()
            #elif h0_init_mode =='random':
            #    self.h0.normal_(std=3)


        self.wrec, self.wi_full, self.wo_full = [None] * 3
        self.define_proxy_parameters()

    def define_proxy_parameters(self):        
        zt = torch.zeros(self.input_size,self.input_size)
        na = torch.cat((zt,self.n),0)
        wm = torch.cat((self.m,self.w_chaos),1)
        self.wrec = torch.cat((na.T,wm),0)
        wzt = torch.zeros(self.input_size,self.hidden_size)
        self.wi_full = torch.cat((self.wi,wzt),1)
        self.wo_full = torch.cat((zt,self.wo),0)

        
    def forward(self, input, return_dynamics=False,h0_f_init=None):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: boolean
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        if self.h0_init_mode=='zeros':
            h = torch.zeros(batch_size, self.hidden_size+self.input_size, device=self.m.device)
        elif self.h0_init_mode=='random':
            h = 10*torch.randn(batch_size, self.hidden_size+self.input_size, device=self.m.device)
            h[:,0:self.input_size] = 0
        elif self.h0_init_mode=='specified':
            if h0_f_init is not None:
                h = h0_f_init
                
        #r = self.non_linearity(h)
        r_LMAN = self.non_linearity(h[:,self.input_size:])
        r_X = self.non_linearity_X(h[:,0:self.input_size])
        r = torch.cat((r_X,r_LMAN),1)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size+self.input_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len+1, self.hidden_size + self.input_size, device=self.m.device)
            trajectories[:, 0, :] = h

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.wrec.t()) +
                                                                    input[:, i, :].matmul(self.wi_full))
            #r = self.non_linearity(h)
            r_LMAN = self.non_linearity(h[:,self.input_size:])
            r_X = self.non_linearity_X(h[:,0:self.input_size])
            r = torch.cat((r_X,r_LMAN),1)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i+1, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = ControlLoop(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,self.transfer_function_X,
                             self.train_w_chaos, self.train_wo, self.train_wi, self.train_m,self.train_n,
                             self.w_chaos, self.wo, self.wi, self.m, self.n,self.h0_init_mode)
        new_net.define_proxy_parameters()
        return new_net

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()



class simulateLowRankPerturb(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, rho=0., rank=1,
                 train_wi=False, train_wo=False, train_wrec=True, train_h0=False, train_si=True, train_so=True,
                 wi_init=None, wo_init=None, m_init=None, n_init=None, si_init=None, so_init=None, h0_init=None,wrec_init = None):
        """
        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of quenched noise matrix
        :param rank: int
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param train_si: bool (can't be True if train_wi is already True)
        :param train_so: bool (can't be True if train_wo is already True)
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param m_init: torch tensor of shape (hidden_size, rank)
        :param n_init: torch tensor of shape (hidden_size, rank)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        :param h0_init: torch tensor of shape (hidden_size)
        """
        super(simulateLowRankPerturb, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.rank = rank
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_si = train_si
        self.train_so = train_so
        self.non_linearity = torch.tanh

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        if not train_si:
            self.si.requires_grad = False
        self.m = nn.Parameter(torch.Tensor(hidden_size, rank))
        self.n = nn.Parameter(torch.Tensor(hidden_size, rank))
        if not train_wrec:
            self.m.requires_grad = False
            self.n.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        else:
            self.wo.requires_grad = False
        if not train_so:
            self.so.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False
        self.rec_noise = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.rec_noise.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if wrec_init is None:
                if self.rho > 0:
                    self.rec_noise.normal_(std=self.rho / sqrt(hidden_size))
                else:
                    self.rec_noise.zero_()
            else:
                self.rec_noise.copy_(wrec_init)
            if m_init is None:
                self.m.normal_(std=1 / sqrt(hidden_size))
            else:
                self.m.copy_(m_init)
            if n_init is None:
                self.n.normal_(std=1 / sqrt(hidden_size))
            else:
                self.n.copy_(n_init)
            if wo_init is None:
                self.wo.normal_(std=2 / hidden_size)
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
        self.wrec, self.wi_full, self.wo_full = [None] * 3
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wrec = self.m.matmul(self.n.t()) + self.rec_noise
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False,h0_f_init=None):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: boolean
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        if h0_f_init is not None:
            h = h0_f_init
        else:
            h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len+1, self.hidden_size, device=self.m.device)
            trajectories[:, 0, :] = h

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.wrec.t()) +
                                                                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i+1, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = simulateLowRankPerturb(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                             self.rho, self.rank, self.train_wi, self.train_wo, self.train_wrec, self.train_h0,
                             self.train_si, self.train_so, self.wi, self.wo, self.m, self.n, self.si, self.so)
        new_net.rec_noise.copy_(self.rec_noise)  # in case correlations with the noise were relevant
        new_net.define_proxy_parameters()
        return new_net

    def resample_connectivity_noise(self):
        self.rec_noise.normal_(std=self.rho / sqrt(self.hidden_size))
        self.define_proxy_parameters()

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()

    def svd_reparametrization(self):
        """
        Orthogonalize m and n via SVD
        """
        with torch.no_grad():
            structure = (self.m @ self.n.t()).numpy()
            m, s, n = np.linalg.svd(structure, full_matrices=False)
            m, s, n = m[:, :self.rank], s[:self.rank], n[:self.rank, :]
            self.m.set_(torch.from_numpy(m * np.sqrt(s)))
            self.n.set_(torch.from_numpy(n.transpose() * np.sqrt(s)))
            self.define_proxy_parameters()





class LowRankRNN_AdrianMay2021(nn.Module):
    """
    This class implements the low-rank RNN. Instead of being parametrized by an NxN connectivity matrix, it is
    parametrized by two Nxr matrices m and n such that the connectivity is m * n^T
    """

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, rank=1,
                 train_wi=False, train_wo=False, train_wrec=True, train_h0=False, train_si=True, train_so=True,
                 wi_init=None, wo_init=None, m_init=None, n_init=None, si_init=None, so_init=None, h0_init=None):
        """
        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float, value of dt/tau
        :param rank: int
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param train_si: bool
        :param train_so: bool
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param m_init: torch tensor of shape (hidden_size, rank)
        :param n_init: torch tensor of shape (hidden_size, rank)
        :param si_init: torch tensor of shape (input_size)
        :param so_init: torch tensor of shape (output_size)
        :param h0_init: torch tensor of shape (hidden_size)
        """
        super(LowRankRNN_AdrianMay2021, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rank = rank
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_si = train_si
        self.train_so = train_so
        self.non_linearity = torch.tanh

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        if not train_si:
            self.si.requires_grad = False
        self.m = nn.Parameter(torch.Tensor(hidden_size, rank))
        self.n = nn.Parameter(torch.Tensor(hidden_size, rank))
        if not train_wrec:
            self.m.requires_grad = False
            self.n.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        if not train_wo:
            self.wo.requires_grad = False
        if not train_so:
            self.so.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if m_init is None:
                self.m.normal_()
            else:
                self.m.copy_(m_init)
            if n_init is None:
                self.n.normal_()
            else:
                self.n.copy_(n_init)
            if wo_init is None:
                self.wo.normal_(std=4.)
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
        self.wrec, self.wi_full, self.wo_full = [None] * 3
        self._define_proxy_parameters()

    def _define_proxy_parameters(self):
        self.wrec = None
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: boolean
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self._define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len + 1, self.hidden_size, device=self.m.device)
            trajectories[:, 0, :] = h

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (
                    -h + r.matmul(self.n).matmul(self.m.t()) / self.hidden_size +
                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full) / self.hidden_size
            if return_dynamics:
                trajectories[:, i + 1, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = LowRankRNN_AdrianMay2021(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                             self.rank, self.train_wi, self.train_wo, self.train_wrec, self.train_h0, self.train_si,
                             self.train_so, self.wi, self.wo, self.m, self.n, self.si, self.so)
        new_net._define_proxy_parameters()
        return new_net

    def load_state_dict(self, state_dict, strict=True):
        """
        override
        """
        if 'rec_noise' in state_dict:
            del state_dict['rec_noise']
        super().load_state_dict(state_dict, strict)
        self._define_proxy_parameters()

    def svd_reparametrization(self):
        """
        Orthogonalize m and n via SVD
        """
        with torch.no_grad():
            structure = (self.m @ self.n.t()).numpy()
            m, s, n = np.linalg.svd(structure, full_matrices=False)
            m, s, n = m[:, :self.rank], s[:self.rank], n[:self.rank, :]
            self.m.set_(torch.from_numpy(m * np.sqrt(s)))
            self.n.set_(torch.from_numpy(n.transpose() * np.sqrt(s)))
            self._define_proxy_parameters()







class SupportLowRankRNN(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, rank=1, n_supports=1, weights=None,
                 gaussian_basis_dim=None, m_weights_init=None, n_weights_init=None, wi_weights_init=None,
                 wo_weights_init=None, m_biases_init=None, n_biases_init=None, wi_biases_init=None, train_biases=False):
        """

        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of quenched noise matrix
        :param rank: int
        :param n_supports: int, number of cell classes used
        :param weights: list, proportion of total population for each cell class (GMM components weights)
        :param gaussian_basis_dim: dimensionality of the gaussian basis on which weights are learned
        :param m_weights_init: torch tensor of shape (rank, n_supports, gaussian_basis_dim)
        :param n_weights_init: torch tensor of shape (rank, n_supports, gaussian_basis_dim)
        :param wi_weights_init: torch tensor of shape (input_size, n_supports, self.gaussian_basis_dim)
        :param wo_weights_init: torch tensor of shape (output_size, n_supports, self.gaussian_basis_dim)
        :param m_biases_init: torch tensor of shape (rank, n_supports)
        :param n_biases_init: torch tensor of shape (rank, n_supports)
        :param wi_biases_init: torch tensor of shape (input_size, n_supports)
        """
        super(SupportLowRankRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rank = rank
        self.n_supports = n_supports
        self.gaussian_basis_dim = 2 * rank + input_size if gaussian_basis_dim is None else gaussian_basis_dim
        self.non_linearity = torch.tanh

        self.gaussian_basis = nn.Parameter(torch.randn((self.gaussian_basis_dim, hidden_size)), requires_grad=False)
        self.supports = nn.Parameter(torch.zeros((n_supports, hidden_size)), requires_grad=False)
        if weights is None:
            self.weights = nn.Parameter(torch.tensor([1 / hidden_size]))
            l_support = hidden_size // n_supports
            for i in range(n_supports):
                self.supports[i, l_support * i: l_support * (i + 1)] = 1
            self.weights = [l_support / hidden_size] * n_supports
        else:
            k = 0
            self.weights = nn.Parameter(torch.tensor(weights), requires_grad=False)
            for i in range(n_supports):
                self.supports[i, k: k + floor(weights[i] * hidden_size)] = 1
                k += floor(weights[i] * hidden_size)

        # Define parameters
        self.wi_weights = nn.Parameter(torch.Tensor(input_size, n_supports, self.gaussian_basis_dim))
        self.m_weights = nn.Parameter(torch.Tensor(rank, n_supports, self.gaussian_basis_dim))
        self.n_weights = nn.Parameter(torch.Tensor(rank, n_supports, self.gaussian_basis_dim))
        self.wo_weights = nn.Parameter(torch.Tensor(output_size, n_supports, self.gaussian_basis_dim))
        self.wi_biases = nn.Parameter(torch.Tensor(input_size, n_supports), requires_grad=train_biases)
        self.m_biases = nn.Parameter(torch.Tensor(rank, n_supports), requires_grad=train_biases)
        self.n_biases = nn.Parameter(torch.Tensor(rank, n_supports), requires_grad=train_biases)
        self.h0_weights = nn.Parameter(torch.Tensor(n_supports, self.gaussian_basis_dim))
        self.h0_weights.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_weights_init is not None:
                self.wi_weights.copy_(wi_weights_init)
            else:
                self.wi_weights.normal_()
            if m_weights_init is not None:
                self.m_weights.copy_(m_weights_init)
            else:
                self.m_weights.normal_(std=1 / sqrt(hidden_size))
            if n_weights_init is not None:
                self.n_weights.copy_(n_weights_init)
            else:
                self.n_weights.normal_(std=1 / sqrt(hidden_size))
            if wo_weights_init is not None:
                self.wo_weights.copy_(wo_weights_init)
            else:
                self.wo_weights.normal_(std=1 / hidden_size)
            if wi_biases_init is not None:
                self.wi_biases.copy_(wi_biases_init)
            else:
                self.wi_biases.zero_()
            if m_biases_init is not None:
                self.m_biases.copy_(m_biases_init)
            else:
                self.m_biases.zero_()
            if n_biases_init is not None:
                self.n_biases.copy_(n_biases_init)
            else:
                self.n_biases.zero_()
            self.h0_weights.zero_()
        self.wi, self.m, self.n, self.wo, self.h0, self.wi_full, self.wo_full = [None] * 7
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wi = torch.sum((self.wi_weights @ self.gaussian_basis) * self.supports, dim=(1,)) + \
            self.wi_biases @ self.supports
        self.wi_full = self.wi
        self.m = torch.sum((self.m_weights @ self.gaussian_basis) * self.supports, dim=(1,)).t() + \
                 (self.m_biases @ self.supports).t()
        self.n = torch.sum((self.n_weights @ self.gaussian_basis) * self.supports, dim=(1,)).t() + \
                 (self.n_biases @ self.supports).t()
        self.wo = torch.sum((self.wo_weights @ self.gaussian_basis) * self.supports, dim=(1,)).t()
        self.wo_full = self.wo
        self.h0 = torch.sum((self.h0_weights @ self.gaussian_basis) * self.supports, dim=(0,))

    def forward(self, input, return_dynamics=False):
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        self.define_proxy_parameters()
        h = self.h0
        r = self.non_linearity(h)
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size, device=self.m.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.n).matmul(self.m.t()) +
                                                                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = SupportLowRankRNN(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                                    self.rank, self.n_supports, self.weights.tolist(), self.gaussian_basis_dim,
                                    self.m_weights, self.n_weights, self.wi_weights, self.wo_weights, self.m_biases,
                                    self.n_biases, self.wi_biases)
        new_net.gaussian_basis.copy_(self.gaussian_basis)
        new_net.define_proxy_parameters()
        return new_net

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()

    def resample_basis(self):
        self.gaussian_basis.normal_()
        self.define_proxy_parameters()

    # def orthogonalize_basis(self):
    #     for i in range(self.n_supports):
    #         gaussian_chunk = self.gaussian_basis[:, self.supports[i] == 1].view(self.gaussian_basis_dim, -1)
    #         gram_schmidt_pt(gaussian_chunk)
    #         self.gaussian_basis[:, self.supports[i] == 1] = gaussian_chunk
    #     self.gaussian_basis *= sqrt(self.hidden_size // self.n_supports)
    #     self.define_proxy_parameters()


class OptimizedLowRankRNN(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, rho=0., rank=1,
                 train_wi=False, train_wo=False, train_wrec=True,train_m=True, train_h0=False, train_si=True, train_so=True,
                 wi_init=None, wo_init=None, m_init=None, n_init=None, si_init=None, so_init=None, h0_init=None,nl='tanh'):
        """
        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of quenched noise matrix
        :param rank: int
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param train_si: bool (can't be True if train_wi is already True)
        :param train_so: bool (can't be True if train_wo is already True)
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param m_init: torch tensor of shape (hidden_size, rank)
        :param n_init: torch tensor of shape (hidden_size, rank)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        :param h0_init: torch tensor of shape (hidden_size)
        """
        super(OptimizedLowRankRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.rank = rank
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_m = train_m
        self.train_h0 = train_h0
        self.train_si = train_si
        self.train_so = train_so
        self.h0_init = h0_init
        self.nl = nl
        if nl == 'tanh':
            self.non_linearity = torch.tanh
        elif nl == 'relu':
            self.non_linearity = torch.nn.ReLU()

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        if not train_si:
            self.si.requires_grad = False
        self.m = nn.Parameter(torch.Tensor(hidden_size, rank))
        self.n = nn.Parameter(torch.Tensor(hidden_size, rank))
        
        if not train_m:
            self.m.requires_grad = False
        
        if not train_wrec:
            self.m.requires_grad = False
            self.n.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        else:
            self.wo.requires_grad = False
        if not train_so:
            self.so.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if m_init is None:
                self.m.normal_(std=1 / sqrt(hidden_size))
            else:
                self.m.copy_(m_init)
            if n_init is None:
                self.n.normal_(std=1 / sqrt(hidden_size))
            else:
                self.n.copy_(n_init)
            if wo_init is None:
                self.wo.normal_(std=2 / hidden_size)
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                print(h0_init)
                self.h0.copy_(h0_init)
        self.wrec, self.wi_full, self.wo_full = [None] * 3
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wrec = self.m.matmul(self.n.t())
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: boolean
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len+1, self.hidden_size, device=self.m.device)
            trajectories[:, 0, :] = h

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.n).matmul(self.m.t()) +
                                                                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i+1, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = OptimizedLowRankRNN(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                             self.rho, self.rank, self.train_wi, self.train_wo, self.train_wrec, self.train_m, self.train_h0,
                             self.train_si, self.train_so, self.wi, self.wo, self.m, self.n, self.si, self.so,self.h0_init, self.nl)
        new_net.define_proxy_parameters()
        return new_net

    def resample_connectivity_noise(self):
        self.define_proxy_parameters()

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()

    def svd_reparametrization(self):
        """
        Orthogonalize m and n via SVD
        """
        with torch.no_grad():
            structure = (self.m @ self.n.t()).numpy()
            m, s, n = np.linalg.svd(structure, full_matrices=False)
            m, s, n = m[:, :self.rank], s[:self.rank], n[:self.rank, :]
            self.m.set_(torch.from_numpy(m * np.sqrt(s)))
            self.n.set_(torch.from_numpy(n.transpose() * np.sqrt(s)))
            self.define_proxy_parameters()



class NoScalingOptimizedLowRankRNN(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, rho=0., rank=1,
                 train_wi=False, train_wo=False, train_wrec=True, train_h0=False, train_si=True, train_so=True,
                 wi_init=None, wo_init=None, m_init=None, n_init=None, si_init=None, so_init=None, h0_init=None):
        super(NoScalingOptimizedLowRankRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rank = rank
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_si = train_si
        self.train_so = train_so
        self.non_linearity = torch.tanh

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        if not train_si:
            self.si.requires_grad = False
        self.m = nn.Parameter(torch.Tensor(hidden_size, rank))
        self.n = nn.Parameter(torch.Tensor(hidden_size, rank))
        if not train_wrec:
            self.m.requires_grad = False
            self.n.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        if not train_wo:
            self.wo.requires_grad = False
        if not train_so:
            self.so.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if m_init is None:
                self.m.normal_()
            else:
                self.m.copy_(m_init)
            if n_init is None:
                self.n.normal_()
            else:
                self.n.copy_(n_init)
            if wo_init is None:
                self.wo.normal_(std=4.)
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
        self.wrec, self.wi_full, self.wo_full = [None] * 3
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wrec = None
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: boolean
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len+1, self.hidden_size, device=self.m.device)
            trajectories[:, 0, :] = h

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.n).matmul(self.m.t()) / self.hidden_size +
                                                                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full) / self.hidden_size
            if return_dynamics:
                trajectories[:, i+1, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = NoScalingOptimizedLowRankRNN(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                             0., self.rank, self.train_wi, self.train_wo, self.train_wrec, self.train_h0, self.train_si,
                             self.train_so, self.wi, self.wo, self.m, self.n, self.si, self.so)
        new_net.define_proxy_parameters()
        return new_net

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        if 'rec_noise' in state_dict:
            del state_dict['rec_noise']
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()

    def svd_reparametrization(self):
        """
        Orthogonalize m and n via SVD
        """
        with torch.no_grad():
            structure = (self.m @ self.n.t()).numpy()
            m, s, n = np.linalg.svd(structure, full_matrices=False)
            m, s, n = m[:, :self.rank], s[:self.rank], n[:self.rank, :]
            self.m.set_(torch.from_numpy(m * np.sqrt(s)))
            self.n.set_(torch.from_numpy(n.transpose() * np.sqrt(s)))
            self.define_proxy_parameters()
            
            
            
            
class SupportLowRankRNN_withMask(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, rank=1, n_supports=1,
                 gaussian_basis_dim=None, initial_m=None, initial_n=None,initial_unitm=None, initial_unitn=None, initial_wi=None,initial_unitwi=None, initial_wo=None,
                 initial_h0=None,initial_unith0=None,initial_bias=None, train_h0=False,train_bias=False, initial_wi_mask=None,initial_wo_mask=None,initial_m_mask=None,initial_n_mask=None):
        super(SupportLowRankRNN_withMask, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rank = rank
        self.n_supports = n_supports
        self.gaussian_basis_dim = 2 * rank + input_size if gaussian_basis_dim is None else gaussian_basis_dim
        self.non_linearity = torch.tanh

        self.gaussian_basis = nn.Parameter(torch.randn((self.gaussian_basis_dim, hidden_size)), requires_grad=False)
        self.unit_vector = nn.Parameter(torch.ones((1, hidden_size)), requires_grad=False)
        self.supports = nn.Parameter(torch.zeros((n_supports, hidden_size)), requires_grad=False)
        l_support = hidden_size // n_supports
        for i in range(n_supports):
            self.supports[i, l_support * i: l_support * (i + 1)] = 1

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, n_supports, self.gaussian_basis_dim))
        self.unitwi = nn.Parameter(torch.Tensor(input_size, n_supports, 1))
        self.m = nn.Parameter(torch.Tensor(rank, n_supports, self.gaussian_basis_dim))
        self.n = nn.Parameter(torch.Tensor(rank, n_supports, self.gaussian_basis_dim))
        self.unitm = nn.Parameter(torch.Tensor(rank, n_supports, 1))
        self.unitn = nn.Parameter(torch.Tensor(rank, n_supports, 1))
        self.wo = nn.Parameter(torch.Tensor(output_size, n_supports, self.gaussian_basis_dim))
        self.h0 = nn.Parameter(torch.Tensor(n_supports, self.gaussian_basis_dim))
        self.unith0 = nn.Parameter(torch.Tensor(n_supports, 1))
        self.bias = nn.Parameter(torch.Tensor(n_supports, 1))
        
        self.wi_mask = nn.Parameter(torch.Tensor(input_size, n_supports, self.gaussian_basis_dim), requires_grad=False)
        self.unitwi_mask = nn.Parameter(torch.Tensor(input_size, n_supports, 1), requires_grad=False)
        self.m_mask = nn.Parameter(torch.Tensor(rank, n_supports, self.gaussian_basis_dim), requires_grad=False)
        self.n_mask = nn.Parameter(torch.Tensor(rank, n_supports, self.gaussian_basis_dim), requires_grad=False)
        self.unitm_mask = nn.Parameter(torch.Tensor(rank, n_supports, 1), requires_grad=False)
        self.unitn_mask = nn.Parameter(torch.Tensor(rank, n_supports, 1), requires_grad=False)
        self.wo_mask = nn.Parameter(torch.Tensor(output_size, n_supports, self.gaussian_basis_dim), requires_grad=False)
        self.h0_mask = nn.Parameter(torch.Tensor(n_supports, self.gaussian_basis_dim), requires_grad=False)
        self.unith0_mask = nn.Parameter(torch.Tensor(n_supports, 1), requires_grad=False)
        self.bias_mask = nn.Parameter(torch.Tensor(n_supports, 1), requires_grad=False)
        
        if not train_h0:
            self.h0.requires_grad = False
            self.unith0.requires_grad = False
        if not train_bias:
            self.bias.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if initial_wi is not None:
                self.wi.copy_(initial_wi)
                if initial_wi_mask is not None:
                    maskc = initial_wi_mask
                else:
                    maskc=torch.where(initial_wi !=0,torch.ones_like(initial_wi),torch.zeros_like(initial_wi))
                self.wi_mask.copy_(maskc)
            else:
                self.wi.zero_()
                self.wi_mask.zero_()
            if initial_unitwi is not None:
                self.unitwi.copy_(initial_unitwi)
                maskc=torch.where(initial_unitwi !=0,torch.ones_like(initial_unitwi),torch.zeros_like(initial_unitwi))
                self.unitwi_mask.copy_(maskc)
            else:
                self.unitwi.zero_()
                self.unitwi_mask.zero_()
            if initial_m is not None:
                self.m.copy_(initial_m)
                if initial_m_mask is not None:
                    maskc = initial_m_mask
                else:
                    maskc=torch.where(initial_m !=0,torch.ones_like(initial_m),torch.zeros_like(initial_m))
                self.m_mask.copy_(maskc)
            else:
                self.m.zero_()
                self.m_mask.zero_()
            if initial_n is not None:
                self.n.copy_(initial_n)
                if initial_n_mask is not None:
                    maskc = initial_n_mask
                else:
                    maskc=torch.where(initial_n !=0,torch.ones_like(initial_n),torch.zeros_like(initial_n))
                self.n_mask.copy_(maskc)
            else:
                self.n.zero_()
                self.n_mask.zero_()
            if initial_unitm is not None:
                self.unitm.copy_(initial_unitm)
                maskc=torch.where(initial_unitm !=0,torch.ones_like(initial_unitm),torch.zeros_like(initial_unitm))
                self.unitm_mask.copy_(maskc)
            else:
                self.unitm.zero_()
                self.unitm_mask.zero_()
            if initial_unitn is not None:
                self.unitn.copy_(initial_unitn)
                maskc=torch.where(initial_unitn !=0,torch.ones_like(initial_unitn),torch.zeros_like(initial_unitn))
                self.unitn_mask.copy_(maskc)
            else:
                self.unitn.zero_()
                self.unitn_mask.zero_()
            if initial_wo is not None:
                self.wo.copy_(initial_wo)
                if initial_wo_mask is not None:
                    maskc = initial_wo_mask
                else:
                    maskc=torch.where(initial_wo !=0,torch.ones_like(initial_wo),torch.zeros_like(initial_wo))
                self.wo_mask.copy_(maskc)
            else:
                self.wo.zero_()
                self.wo_mask.zero_()
            if initial_h0 is not None:
                self.h0.copy_(initial_h0)
                maskc=torch.where(initial_h0 !=0,torch.ones_like(initial_h0),torch.zeros_like(initial_h0))
                self.h0_mask.copy_(maskc)
            else:
                self.h0.zero_()
                self.h0_mask.zero_()
            if initial_unith0 is not None:
                self.unith0.copy_(initial_unith0)
                maskc=torch.where(initial_unith0 !=0,torch.ones_like(initial_unith0),torch.zeros_like(initial_unith0))
                self.unith0_mask.copy_(maskc)
            else:
                self.unith0.zero_() 
                self.unith0_mask.zero_()
            if initial_bias is not None:
                self.bias.copy_(initial_bias)
                maskc=torch.where(initial_bias !=0,torch.ones_like(initial_bias),torch.zeros_like(initial_bias))
                self.bias_mask.copy_(maskc)
            else:
                self.bias.zero_()  
                self.bias_mask.zero_()
                
        self.wi_full, self.m_rec, self.n_rec, self.wo_full, self.w_rec, self.h0_full, self.bias_full = [None]*7
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wi_full = torch.sum((self.wi @ self.gaussian_basis) * self.supports, dim=(1,))+ \
        torch.sum((self.unitwi @ self.unit_vector) * self.supports, dim=(1,))
        self.m_rec = torch.sum((self.m @ self.gaussian_basis) * self.supports, dim=(1,)).t() + \
        torch.sum((self.unitm @ self.unit_vector) * self.supports, dim=(1,)).t()
        self.n_rec = torch.sum((self.n @ self.gaussian_basis) * self.supports, dim=(1,)).t()+ \
        torch.sum((self.unitn @ self.unit_vector) * self.supports, dim=(1,)).t()
        self.wo_full = torch.sum((self.wo @ self.gaussian_basis) * self.supports, dim=(1,)).t()
        self.w_rec = self.m_rec.matmul(self.n_rec.t())
        self.h0_full = torch.sum((self.h0 @ self.gaussian_basis) * self.supports, dim=(0,)) + \
        torch.sum((self.unith0 @ self.unit_vector) * self.supports, dim=(0,))
        self.bias_full = torch.sum((self.bias @ self.unit_vector) * self.supports, dim=(0,))
        
    def forward(self, input, return_dynamics=False):
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        self.define_proxy_parameters()
        h = self.h0_full
        r = self.non_linearity(h)
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m_rec.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m_rec.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len, self.hidden_size, device=self.m_rec.device)

        # simulation loop
        for i in range(seq_len):
            h = h + self.bias_full + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.w_rec.t()) +
                                                                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = SupportLowRankRNN_withMask(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                                    self.rank, self.n_supports, self.gaussian_basis_dim, self.m, self.n,self.unitm,self.unitn, self.wi,
                                    self.unitwi, self.wo, self.h0,self.unith0, self.bias)
        new_net.gaussian_basis.copy_(self.gaussian_basis)
        new_net.define_proxy_parameters()
        return new_net

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()

    def resample_basis(self):
        self.gaussian_basis.normal_()
        self.define_proxy_parameters()

    def orthogonalize_basis(self):
        for i in range(self.n_supports):
            gaussian_chunk = self.gaussian_basis[:, self.supports[i] == 1].view(self.gaussian_basis_dim, -1)
            gram_schmidt_pt(gaussian_chunk)
            self.gaussian_basis[:, self.supports[i] == 1] = gaussian_chunk
        self.gaussian_basis *= sqrt(self.hidden_size // self.n_supports)
        self.define_proxy_parameters()



def net_from_covariances(covariances, network_size=1024, rank = 1, input_size = 1, output_size = 1,noise_std=None,alpha = 0.2):
#    X = np.vstack(make_vecs(net)).transpose()
#    _, counts = np.unique(z, return_counts=True)
#    n_components = counts.shape[0]
#    weights = counts / net.hidden_size
#    means = np.zeros((n_components, X.shape[1]))
#    covariances = [np.cov(X[z == i].transpose()) for i in range(n_components)]

    n_components = len(covariances)
    weights = np.ones(n_components)/n_components
    means = np.zeros((n_components, covariances[0].shape[1]))
    
    basis_dim = 2 * rank + input_size + output_size
    m_init = torch.zeros(rank, n_components, basis_dim)
    n_init = torch.zeros(rank, n_components, basis_dim)
    wi_init = torch.zeros(input_size, n_components, basis_dim)
    wo_init = torch.zeros(output_size, n_components, basis_dim)

    m_means = torch.from_numpy(means[:, :rank]).t() / sqrt(network_size)
    n_means = torch.from_numpy(means[:, rank: 2*rank]).t() / sqrt(network_size)
    wi_means = torch.from_numpy(means[:, 2*rank: 2*rank + input_size]).t()

    for i in range(n_components):
        # Compute Gramian matrix of the basis we have to build
        G = covariances[i]
        # compute coefficients on the basis of iid normal vectors
        X_reduced = gram_factorization(G)
        #X_reduced = np.linalg.cholesky(G)
        for k in range(rank):
            m_init[k, i] = torch.from_numpy(X_reduced[k])# / sqrt(network_size)
            n_init[k, i] = torch.from_numpy(X_reduced[rank + k])# / sqrt(network_size)
        for k in range(input_size):
            wi_init[k, i] = torch.from_numpy(X_reduced[2 * rank + k])
        for k in range(output_size):
            wo_init[k, i] = torch.from_numpy(X_reduced[2 * rank + input_size + k])# / network_size

    if noise_std is not None:
        nstd = noise_std
    else:
        nstd = 0

    net = SupportLowRankRNN(input_size, network_size, output_size, nstd, alpha, rank, n_components,weights,
                              gaussian_basis_dim=basis_dim, m_weights_init=m_init, n_weights_init= n_init, wi_weights_init=wi_init, wo_weights_init=wo_init)
    return net


class OptimizedLowRankRNN_reg(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, noise_std, alpha, rho=0., rank=1,
                 train_wi=False, train_wo=False, train_wrec=True, train_h0=False, train_si=True, train_so=True,
                 wi_init=None, wo_init=None, m_init=None, n_init=None, si_init=None, so_init=None, h0_init=None):
        """
        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of quenched noise matrix
        :param rank: int
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param train_si: bool (can't be True if train_wi is already True)
        :param train_so: bool (can't be True if train_wo is already True)
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param m_init: torch tensor of shape (hidden_size, rank)
        :param n_init: torch tensor of shape (hidden_size, rank)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        :param h0_init: torch tensor of shape (hidden_size)
        """
        super(OptimizedLowRankRNN_reg, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.rank = rank
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_wrec = train_wrec
        self.train_h0 = train_h0
        self.train_si = train_si
        self.train_so = train_so
        self.non_linearity = torch.tanh

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        if not train_si:
            self.si.requires_grad = False
        self.m = nn.Parameter(torch.Tensor(hidden_size, rank))
        self.n = nn.Parameter(torch.Tensor(hidden_size, rank))
        if not train_wrec:
            self.m.requires_grad = False
            self.n.requires_grad = False
        self.wo = nn.Parameter(torch.Tensor(hidden_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        else:
            self.wo.requires_grad = False
        if not train_so:
            self.so.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if m_init is None:
                self.m.normal_(std=1 / sqrt(hidden_size))
            else:
                self.m.copy_(m_init)
            if n_init is None:
                self.n.normal_(std=1 / sqrt(hidden_size))
            else:
                self.n.copy_(n_init)
            if wo_init is None:
                self.wo.normal_(std=2 / hidden_size)
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
        self.wrec, self.wi_full, self.wo_full = [None] * 3
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wrec = self.m.matmul(self.n.t())
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: boolean
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len+1, self.hidden_size, device=self.m.device)
            trajectories[:, 0, :] = h

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.n).matmul(self.m.t()) +
                                                                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i+1, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = OptimizedLowRankRNN_reg(self.input_size, self.hidden_size, self.output_size, self.noise_std, self.alpha,
                             self.rho, self.rank, self.train_wi, self.train_wo, self.train_wrec, self.train_h0,
                             self.train_si, self.train_so, self.wi, self.wo, self.m, self.n, self.si, self.so)
        new_net.define_proxy_parameters()
        return new_net

    def resample_connectivity_noise(self):
        self.define_proxy_parameters()

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()

    def svd_reparametrization(self):
        """
        Orthogonalize m and n via SVD
        """
        with torch.no_grad():
            structure = (self.m @ self.n.t()).numpy()
            m, s, n = np.linalg.svd(structure, full_matrices=False)
            m, s, n = m[:, :self.rank], s[:self.rank], n[:self.rank, :]
            self.m.set_(torch.from_numpy(m * np.sqrt(s)))
            self.n.set_(torch.from_numpy(n.transpose() * np.sqrt(s)))
            self.define_proxy_parameters()


class cortex_thalamus(nn.Module):

    def __init__(self, input_size, ctx_size, th_size, output_size, noise_std, alpha, rho=0., rank_ctx=1,rank_th=1,
                 train_wi=False, train_wo=False, train_cortex=False,train_ctxth = True,train_thctx = True, train_h0=False,
                 train_si=True, train_so=True,
                 wi_init=None, wo_init=None, m_ctx_init=None, n_ctx_init=None, m_th_init=None, n_th_init = None,
                 si_init=None, so_init=None, h0_init=None):
        """
        :param input_size: int
        :param hidden_size: int
        :param output_size: int
        :param noise_std: float
        :param alpha: float
        :param rho: float, std of quenched noise matrix
        :param rank: int
        :param train_wi: bool
        :param train_wo: bool
        :param train_wrec: bool
        :param train_h0: bool
        :param train_si: bool (can't be True if train_wi is already True)
        :param train_so: bool (can't be True if train_wo is already True)
        :param wi_init: torch tensor of shape (input_dim, hidden_size)
        :param wo_init: torch tensor of shape (hidden_size, output_dim)
        :param m_init: torch tensor of shape (hidden_size, rank)
        :param n_init: torch tensor of shape (hidden_size, rank)
        :param si_init: input scaling, torch tensor of shape (input_dim)
        :param so_init: output scaling, torch tensor of shape (output_dim)
        :param h0_init: torch tensor of shape (hidden_size)
        """
        super(cortex_thalamus, self).__init__()
        self.input_size = input_size
        self.ctx_size = ctx_size
        self.th_size = th_size
        self.output_size = output_size
        self.noise_std = noise_std
        self.alpha = alpha
        self.rho = rho
        self.rank = rank
        self.train_wi = train_wi
        self.train_wo = train_wo
        self.train_cortex = train_cortex
        self.train_ctxth = train_thctx
        self.train_h0 = train_h0
        self.train_si = train_si
        self.train_so = train_so
        self.non_linearity = torch.tanh

        # Define parameters
        self.wi = nn.Parameter(torch.Tensor(input_size, ctx_size))
        self.si = nn.Parameter(torch.Tensor(input_size))
        if train_wi:
            self.si.requires_grad = False
        else:
            self.wi.requires_grad = False
        if not train_si:
            self.si.requires_grad = False

        self.m_ctx = nn.Parameter(torch.Tensor(ctx_size, rank_ctx))
        self.n_ctx = nn.Parameter(torch.Tensor(ctx_size, rank_ctx))
        if not train_ctx:
            self.m_ctx.requires_grad = False
            self.n_ctx.requires_grad = False
                
        self.m_th = nn.Parameter(torch.Tensor(th_size, rank_th))
        self.n_th = nn.Parameter(torch.Tensor(th_size, rank_th))
        if not train_ctxth:
            self.m_th.requires_grad = False
        if not train_thctx:
            self.n_th.requires_grad = False
    
        self.wo = nn.Parameter(torch.Tensor(ctx_size, output_size))
        self.so = nn.Parameter(torch.Tensor(output_size))
        if train_wo:
            self.so.requires_grad = False
        else:
            self.wo.requires_grad = False
        if not train_so:
            self.so.requires_grad = False
        self.h0 = nn.Parameter(torch.Tensor(hidden_size))
        if not train_h0:
            self.h0.requires_grad = False
        self.rec_noise = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.rec_noise.requires_grad = False

        # Initialize parameters
        with torch.no_grad():
            if wi_init is None:
                self.wi.normal_()
            else:
                self.wi.copy_(wi_init)
            if si_init is None:
                self.si.set_(torch.ones_like(self.si))
            else:
                self.si.copy_(si_init)
            if self.rho > 0:
                self.rec_noise.normal_(std=self.rho / sqrt(ctx_size))
            else:
                self.rec_noise.zero_()
            if m_ctx_init is None:
                self.m_ctx.normal_(std=1 / sqrt(ctx_size))
            else:
                self.m_ctx.copy_(m_ctx_init)
            if n_ctx_init is None:
                self.n_ctx.normal_(std=1 / sqrt(ctx_size))
            else:
                self.n_ctx.copy_(n_ctx_init)
                
            if m_th_init is None:
                self.m_th.normal_(std=1 / sqrt(th_size))
            else:
                self.m_th.copy_(m_th_init)
            if n_th_init is None:
                self.n_th.normal_(std=1 / sqrt(th_size))
            else:
                self.n_th.copy_(n_th_init)
            if wo_init is None:
                self.wo.normal_(std=2 / ctx_size)
            else:
                self.wo.copy_(wo_init)
            if so_init is None:
                self.so.set_(torch.ones_like(self.so))
            else:
                self.so.copy_(so_init)
            if h0_init is None:
                self.h0.zero_()
            else:
                self.h0.copy_(h0_init)
        self.wrec, self.wi_full, self.wo_full = [None] * 3
        self.define_proxy_parameters()

    def define_proxy_parameters(self):
        self.wrec = self.m.matmul(self.n.t()) + self.rec_noise
        self.wi_full = (self.wi.t() * self.si).t()
        self.wo_full = self.wo * self.so

    def forward(self, input, return_dynamics=False,h0_f_init=None):
        """
        :param input: tensor of shape (batch_size, #timesteps, input_dimension)
        Important: the 3 dimensions need to be present, even if they are of size 1.
        :param return_dynamics: boolean
        :return: if return_dynamics=False, output tensor of shape (batch_size, #timesteps, output_dimension)
                 if return_dynamics=True, (output tensor, trajectories tensor of shape (batch_size, #timesteps, #hidden_units))
        """
        batch_size = input.shape[0]
        seq_len = input.shape[1]
        if h0_f_init is not None:
            h = h0_f_init
        else:
            h = self.h0
        r = self.non_linearity(h)
        self.define_proxy_parameters()
        noise = torch.randn(batch_size, seq_len, self.hidden_size, device=self.m.device)
        output = torch.zeros(batch_size, seq_len, self.output_size, device=self.m.device)
        if return_dynamics:
            trajectories = torch.zeros(batch_size, seq_len+1, self.hidden_size, device=self.m.device)
            trajectories[:, 0, :] = h

        # simulation loop
        for i in range(seq_len):
            h = h + self.noise_std * noise[:, i, :] + self.alpha * (-h + r.matmul(self.wrec.t()) +
                                                                    input[:, i, :].matmul(self.wi_full))
            r = self.non_linearity(h)
            output[:, i, :] = r.matmul(self.wo_full)
            if return_dynamics:
                trajectories[:, i+1, :] = h

        if not return_dynamics:
            return output
        else:
            return output, trajectories

    def clone(self):
        new_net = cortex_thalamus(self.input_size, self.ctx_size, self.th_size, self.output_size, self.noise_std, self.alpha, self.rho, self.rank_ctx,self.rank_th,
                 self.train_wi, self.train_wo, self.train_cortex,self.train_ctxth, self.train_thctx, self.train_h0,
                 self.train_si, self.train_so,
                 self.wi_init, self.wo_init, self.cortex_init, self.ctxth_init, self.thctx_init,
                 self.si_init, self.so_init, self.h0_init)
        new_net.rec_noise.copy_(self.rec_noise)  # in case correlations with the noise were relevant
        new_net.define_proxy_parameters()
        return new_net

    def resample_connectivity_noise(self):
        self.rec_noise.normal_(std=self.rho / sqrt(self.hidden_size))
        self.define_proxy_parameters()

    def load_state_dict(self, state_dict, strict=True):
        """
        override to recompute w_rec on loading
        """
        super().load_state_dict(state_dict, strict)
        self.define_proxy_parameters()

    def svd_reparametrization(self):
        """
        Orthogonalize m and n via SVD
        """
        with torch.no_grad():
            structure = (self.m @ self.n.t()).numpy()
            m, s, n = np.linalg.svd(structure, full_matrices=False)
            m, s, n = m[:, :self.rank], s[:self.rank], n[:self.rank, :]
            self.m.set_(torch.from_numpy(m * np.sqrt(s)))
            self.n.set_(torch.from_numpy(n.transpose() * np.sqrt(s)))
            self.define_proxy_parameters()





