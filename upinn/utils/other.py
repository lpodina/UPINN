

def add_noise(X,noise,seed=5):
    np.random.seed(seed)
    # Add noise according to the mean
    xbar = np.mean(X, axis=0)
    X_n= X + noise * xbar * np.random.randn(*X.shape)
    return X_n


def process_pickle_ht():
    with open('log_growth.pickle', 'rb') as handle:
        data = pickle.load(handle)

    print(data["taus"].shape)
    print(data["ht"].shape)

    plt.xlabel("Tau")
    plt.ylabel("Hidden term")
    plt.plot(data["taus"],data["ht"],'o',label='inferred hidden term')
    plt.plot(data["taus"],(data["alphas"]**2)/(1 + data["alphas"]**2),'o',label='true hidden term')
    plt.grid()
    plt.legend()
    plt.savefig(f'plots/hidden_term')
