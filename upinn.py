
import numpy as np
import torch
import itertools
from collections import OrderedDict
import utils
import matplotlib.pyplot as plt

def residual_fun(solution):
    # define the interaction with the collocation points object
    u = solution.vars.u
    t = solution.inputs.t
    du_dt = solution.derivatives.u.t
    K_net = solution.f_nets["K(T)"](u)
    r = solution.params.r

    return du_dt - r*u*(1 - u/K_net)

device = 'cuda'


class DNN(torch.nn.Module):
    def __init__(self,layers, input_scale, output_scale, out_activation, name):
        '''
        Deep neural network class (fully-connected network)
        that will be used for the surrogate solution and also for representing the hidden term

        Parameters
        ----------
        layers: list of ints
        the hidden layers shapes in order

        input_scale: tuple of (minval_input, maxval_input) which are floats
        the input to the fully-connected NN will be scaled with minval_input being the min value
        and maxval_input being the max value

        output_scale: float
        scale the output of the NN by this if you want

        out_activation: an activation function that PyTorch understands
        the activation of the last layer

        Returns
        -------
        model: DNN instance
        DNN instance

        '''
        super(DNN, self).__init__()

        self.output_scale = output_scale
        self.name = name # this is just to keep track which object the DNN is used for

        # parameters
        self.depth = len(layers) - 1
        self.minval_input = input_scale[0]
        self.maxval_input = input_scale[1]
        # breakpoint()

        if len(self.minval_input.shape) == 1:
            self.minval_input = torch.unsqueeze(self.minval_input,dim=0)
        if len(self.maxval_input.shape) == 1:
            self.maxval_input = torch.unsqueeze(self.maxval_input,dim=0)

        # set up layer order dict
        self.activation = torch.nn.Tanh

        layer_list = list()
        for i in range(self.depth - 1):
            layer_list.append(
                ('layer_%d' % i, torch.nn.Linear(layers[i], layers[i+1]))
            )
            layer_list.append(('activation_%d' % i, self.activation()))

        layer_list.append(
            ('layer_%d' % (self.depth - 1), torch.nn.Linear(layers[-2], layers[-1]))
        )
        if out_activation is not None:
            layer_list.append(('activation_%d' % self.depth, out_activation))
        layerDict = OrderedDict(layer_list)

        # deploy layers
        self.layers = torch.nn.Sequential(layerDict)
        self.layer_list = layers
        self.double()

    def forward(self, x):
        # breakpoint()
        res = (x - self.minval_input) / (self.maxval_input - self.minval_input)
        # res = res.to(torch.float32)
        out = self.layers(res)
        out_scale_tensor = torch.tensor(self.output_scale).to(device) # scale if you like
        res2 = out*out_scale_tensor
        return res2

class DataPoints(): # for now, only u and t
    def __init__(self,u,t,var_names=None,input_names=None):
        self.u = torch.tensor(u,requires_grad=True).to(device)
        self.t = torch.tensor(t,requires_grad=True).to(device)

        if len(self.u.shape) == 1:
            self.u = torch.unsqueeze(self.u,dim=1)
        if len(self.t.shape) == 1:
            self.t = torch.unsqueeze(self.t,dim=1)
        
        self.num_vars = self.u.shape[1]
        self.num_inputs = self.t.shape[1]

        if var_names is None:
            self.var_names = [f"u_{i+1}" for i in range(self.num_vars)]
        else: self.var_names = var_names

        if input_names is None:
            self.input_names = [f"t_{i+1}" for i in range(self.num_inputs)]
        else: self.input_names = input_names

        self.min_u = torch.min(self.u,dim=0)[0]
        self.max_u = torch.max(self.u,dim=0)[0]
        self.min_t = torch.min(self.t,dim=0)[0]
        self.max_t = torch.max(self.t,dim=0)[0]

        self.vars, self.inputs = self.update_vars_dict()

    def update_vars_dict(self): # create a dictionary with data from each variable
        vars_dict = {}
        for i,name in zip(range(self.num_vars), self.var_names):
            vars_dict[name] = torch.unsqueeze(self.u[:,i],dim=1)
        
        inputs_dict = {}
        for i,name in zip(range(self.num_inputs), self.input_names):
            inputs_dict[name] = torch.unsqueeze(self.t[:,i],dim=1)

        return vars_dict, inputs_dict


class CollocationPoints():
    def __init__(self,training_data,steps=200):
        self.steps = steps
        self.training_data = training_data
        self.num_inputs = training_data.num_inputs
        self.num_vars = training_data.num_vars
        self.input_names = training_data.input_names
        self.var_names = training_data.var_names

        self.t_colloc = self.construct_t_colloc(training_data)
        self.inputs_dict = self.to_vars_dict()
    
    def to_vars_dict(self): # create vars dict from the current collocation points
        inputs_dict = {}
        for i,name in zip(range(self.num_inputs), self.input_names):
            inputs_dict[name] = torch.unsqueeze(self.t_colloc[:,i],dim=1)
        return inputs_dict

    def construct_t_colloc(self,training_data): # handle two cases
        if training_data.num_inputs == 1: # scalar
            t_colloc = torch.unsqueeze(torch.linspace(training_data.min_t.item(),training_data.max_t.item(),self.steps),dim=1).to(device)
        else:
            collocation_rows = []
            for i in range(training_data.num_inputs):
                collocation_pts = torch.linspace(training_data.min_t[i],training_data.max_t[i],self.steps)
                collocation_rows.append(collocation_pts)
            t_colloc = torch.tensor([list(p) for p in itertools.product(*tuple(collocation_rows))]).to(device)
        t_colloc.requires_grad = True
        return t_colloc


class SolutionNet(): # internal access only
    def __init__(self,residual_fun,data,collocation_points,f_net_dict,output_scale=None,ll_activation=None,data_error_fun='mse'):
        self.collocation_points = collocation_points
        self.data = data
        self.num_inputs = data.num_inputs
        self.num_vars = data.num_vars
        self.var_names = data.var_names
        self.input_names = data.input_names
        self.residual_fun = residual_fun

        self.output_scale = output_scale if output_scale else 1.0
        self.ll_activation = ll_activation

        if data_error_fun == "mse":
            self.data_error_fun = utils.data_loss_mse
        else:
            raise NotImplementedError("Unknown data error function")
        
        self.dnn = DNN([self.num_inputs, 20, 128, 128, 128, 128, 128, 128, 128, self.num_vars],(self.data.min_t,self.data.max_t),self.output_scale,self.ll_activation,'solution').to(device)
        self.derivatives = None
        self.vars = None
        self.inputs = None
        self.f_nets = f_net_dict
        self.update_vars_colloc()
        self.update_derivatives()
        self.update_inputs()

    def update_inputs(self):
        self.inputs = self.collocation_points.inputs_dict

    def update_vars_colloc(self):
        vars_dict = {}
        variables_colloc = self.dnn(self.collocation_points.t_colloc)
        for i,name in zip(range(self.num_vars),self.var_names):
            vars_dict[name] = torch.unsqueeze(variables_colloc[:,i],dim=1)
        self.vars = vars_dict

    def compute_pinn_loss(self):
        self.update_vars_colloc()
        self.update_derivatives()

        residual = self.residual_fun(self)
        return torch.sum(torch.square(residual))

    def compute_mse_loss(self):
        self.update_vars_colloc()
        self.update_derivatives()

        surrogate_solution = self.dnn(self.data.t)
        error = self.data_error_fun(self.data.u,surrogate_solution)
        return error
    
    def autograd(self,y,x):
        '''
        Take gradient of y w.r.t x

        '''
        gradient = torch.autograd.grad(
            y, x,
            grad_outputs=torch.ones_like(y),
            retain_graph=True,
            create_graph=True
        )[0] # this is w.r.t. only time
        return gradient

    def update_derivatives(self):
        derivatives = {}
        u_colloc = self.dnn(self.collocation_points.t_colloc)
        for i,var_name in zip(range(self.num_vars),self.var_names):
            autograds = self.autograd(u_colloc[:,i],self.collocation_points.t_colloc)
            for j,input_name in zip(range(self.num_inputs),self.input_names):
                derivatives[var_name + "_" + input_name] = torch.unsqueeze(autograds[:,j],dim=1)
        self.derivatives = derivatives

    def get_all_dnn_parameters(self):
        f_net_params = list(itertools.chain.from_iterable([list(f_net.dnn.parameters()) for f_net in self.f_nets.values()]))
        return list(self.dnn.parameters()) + f_net_params

    def predict(self):
        return {k: v.cpu().detach().numpy() for k,v in self.inputs.items()},\
               {k: v.cpu().detach().numpy() for k,v in self.vars.items()}
    
    def BFGS_loss_function(self):
        mse_loss_result = self.compute_mse_loss()
        pinn_loss_result = self.compute_pinn_loss()
        print(f"BFGS mse_loss={mse_loss_result.item()}, pinn_loss={pinn_loss_result.item()}")
        return mse_loss_result + pinn_loss_result

class FNet(): # this can subclass an abstract class
    def __init__(self,num_inputs,num_outputs,data,name,output_scale=None,input_min=None,input_max=None,ll_activation=None):
        self.name = name
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.output_scale = output_scale if output_scale else 1.0
        self.input_min = input_min if input_min else data.t.min() # FIXME not always the best
        self.input_max = input_max if input_max else data.t.max()
        self.ll_activation = ll_activation

        self.dnn = DNN([self.num_inputs,  20, 128, 128, 128, 128, 128, 128, 128, self.num_outputs],(self.input_min,self.input_max),self.output_scale,self.ll_activation,self.name).to(device)

    def __call__(self, input):
        return self.dnn(input.double())


# class PhysicsInformedNN():
#     def __init__(self, f_net_dict
#                  use_pinn_loss=True):
#                 '''PINN class
#                 Models the surrogate solution, and any hidden terms with neural networks. Learns hidden terms

#                 Parameters
#                 ----------
#                 soln_inputs: int
#                 Number of inputs that the surrogate solution should have (e.g. 1 for just time, 2 for time and 1D position)

#                 soln_outputs: int
#                 Numbet_colloc
#                 '''r of outputs that the surrogate solution should have (i.e. number of variables in ODE)

if __name__ == "__main__":

    def residual_fun(solution):
        t = solution.inputs["t_1"]
        du_dt = solution.derivatives["u_1_t_1"]
        f_net = solution.f_nets["cos(t)"](t)

        return du_dt - f_net #torch.cos(t)

    t = np.linspace(0,5,20)
    x = np.linspace(5,10,10)
    u = np.sin(t)

    data = DataPoints(u=u,t=t)
    plt.plot(t,u,'-o')
    plt.savefig('data')
    plt.clf()
    cp = CollocationPoints(data)
    f_net_dict = {"cos(t)": FNet(num_inputs=1,num_outputs=1,data=data,name="cos(t)")}
    soln = SolutionNet(residual_fun,data,cp,f_net_dict)
    mse_error = soln.compute_mse_loss()
    pinn_loss = soln.compute_pinn_loss()

    optimizer_Adam = torch.optim.Adam(soln.get_all_dnn_parameters())
    optimizer_BFGS = torch.optim.LBFGS(
                    soln.get_all_dnn_parameters(),
                    lr=1.0, # 1.0
                    max_iter=50000,
                    max_eval=50000,
                    history_size=50,
                    tolerance_grad=0,#1e-8,
                    tolerance_change=0,#1.0 * np.finfo(float).eps,
                    line_search_fn="strong_wolfe"       # can be "strong_wolfe"
                )
    # set up some learning rate stuff for the optimizer
    max_lr = -1 # -1
    min_lr = -3 # -3

    time_delta = 30000
    warm_ups = 1000
    rate = (min_lr - max_lr) / time_delta

    def lr_schedule(epoch):
        """Linear annealing LR schedule."""
        if epoch < warm_ups:
            return 10**(max_lr)
        elif epoch < time_delta:
            return 10**(rate * (epoch - warm_ups) + max_lr)
        else:
            return 10**min_lr
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer_Adam, lr_lambda=lr_schedule)

    
    for i in range(2000):
        optimizer_Adam.zero_grad()
        mse_error = soln.compute_mse_loss()
        pinn_loss = soln.compute_pinn_loss()
        total_loss = mse_error + pinn_loss
        total_loss.backward(retain_graph=True)

        # Adjust learning weights
        optimizer_Adam.step()
        scheduler.step()
        print()
        print("MSE loss is ",mse_error.item())
        print("PINN loss is ",pinn_loss.item())

    optimizer_BFGS.step(soln.BFGS_loss_function)

    inputs, vars = soln.predict()
    plt.plot(inputs["t_1"],vars["u_1"],'o',label='prediction')
    plt.plot(t,u,'-o',label='data')
    plt.legend()
    plt.savefig('test')
    # pinn = UPINN(, fit_parameters={"p": 0.1}, residual_fun)
    # pinn.train()

