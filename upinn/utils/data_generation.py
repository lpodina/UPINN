
def generate_lv_and_ht(t,ic,params,noise,exp_id,plot_data=True):
    '''
    Generate the Lotka-Volterra data with true hidden term
    True hidden term: - b * x * y

    Parameters
    ----------
    t: numpy arange
    Time input for odeint (time to integrate over)

    ic: 2-len list of floats e.g. [100.0,10.0]
    Initial condition

    params: tuple of (a, b, g, d)
    Parameters for the ODE as shown above, see lotka

    noise: float >= 0
    amount of noise to add to the generated data

    exp_id: int
    ID for this dataset (this is for plotting/saving purposes)

    plot_data: boolean
    If true, plot the data at plots/LV_{exp_id} and hidden term at plots/LV_ht_{exp_id}

    Returns
    -------
    res: tuple of dict and the hidden term
    Data in a dictionary and the hidden term as well

    '''

    X = odeint(lotka, ic, t, args=params) # generate data
    if noise > 0:
        X = add_noise(X,noise) # add noise

    (a, b, g, d) = params # unpack
    ht = - b * X[:,0] * X[:,1]

    if plot_data:
        plt.plot(t,X[:,0],'o',label='x')
        plt.plot(t,X[:,1],'o',label='y')
        plt.xlabel('time')
        plt.ylabel('populations')
        plt.savefig(f'plots/LV_{exp_id}')
        plt.clf()

        plt.plot(t,ht,'o',label='hidden term')
        plt.savefig(f'plots/LV_ht_{exp_id}')
        plt.clf()

    return {"t": t, "u": X}, ht



def generate_data(name,t,ic,params,noise,exp_id,plot_data=False):
    '''
    Generate the data from an ODE

    Parameters
    ----------
    t: numpy arange
    Time input for odeint (time to integrate over)

    ic: list of floats e.g. [100.0,10.0]
    Initial condition

    params: tuple of parameters
    Parameters for the ODE as shown above, see lotka

    noise: float >= 0
    amount of noise to add to the generated data

    exp_id: int
    ID for this dataset (this is for plotting/saving purposes)

    plot_data: boolean
    If true, plot the data at plots/LV_{exp_id} and hidden term at plots/LV_ht_{exp_id}

    Returns
    -------
    res: tuple of dict and the hidden term
    Data in a dictionary and the hidden term as well

    '''
    if name == "bead":
        X = odeint(bead, ic, t, args=params) # generate data
    if name == "bead_simpler":
        X = odeint(bead_simpler, ic, t, args=params) # generate data
    if noise > 0:
        X = add_noise(X,noise) # add noise

    if plot_data:
        for i in range(X.shape[1]):
            plt.plot(t,X[:,i],'o',label=f'X[:,{i}]')
        plt.xlabel('time')
        plt.ylabel('vars')
        plt.legend()
        plt.savefig(f'plots/{name}_{exp_id}')
        plt.clf()

    return {"t": t, "u": X}


