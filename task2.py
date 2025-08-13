"""
NOTE: You are only allowed to edit this file between the lines that say:
    # START EDITING HERE
    # END EDITING HERE

This file contains the CostlySetBanditsAlgo class. Here are the method details:
    - __init__(self, num_arms, horizon, fault): This method is called when the class
        is instantiated. Here, you can add any other member variables that you
        need in your algorithm.
    
    - give_query_set(self): This method is called when the algorithm needs to
        provide a query set to the oracle. The method should return an array of 
        arm indices that specifies the query set.
    
    - get_reward(self, arm_index, reward): This method is called just after the 
        give_query_set method. The method should update the algorithm's internal
        state based on the arm that was pulled and the reward that was received.
"""

import numpy as np
from task1 import Algorithm

# START EDITING HERE
# You can use this space to define any helper functions that you need

def costly_emperical_mean(n,m,reward,cost,relief):
    return ((n - 1) / n)*m + (1 / n) * (reward - relief*cost)

def sigmoid(x):
    return 1/(1 + np.exp(-x))

def ucb(t,u,p,beta):
    if u == 0:
        return 0
    
    return p + beta*np.sqrt(2 * np.log(t) / u)

# END EDITING HERE

class CostlySetBanditsAlgo(Algorithm):
    def __init__(self, num_arms, horizon):
        # You can add any other variables you need here
        self.num_arms = num_arms
        self.horizon = horizon
        # START EDITING HERE
        self.empirical_mean = np.zeros(num_arms)
        self.t = 0
        self.num_pulls = np.zeros(num_arms)
        self.cost = 0
        self.ucb = np.zeros(num_arms)
        self.eps = 1
        self.total = 0
        self.positive = 0
        self.relief = 1
        # END EDITING HERE
    
    def give_query_set(self):
        # START EDITING HERE
        # self.t += 1
        query_set = []
        for i in range(self.num_arms):
            if(self.num_pulls[i] == 0):
                query_set.append(i)
        
        if len(query_set) != 0:
            self.cost = 1/len(query_set)
            return np.array(query_set)
        
        sorted_ucb = self.ucb.argsort()[::-1]
        best_ucb = -float('inf')
        best_k = self.num_arms  
        cum_ucb = 0.0
        for k in range(self.num_arms):
            cum_ucb += self.ucb[sorted_ucb[k]]
            ucb = (cum_ucb - 1) / (k + 1)
            if ucb > best_ucb:
                best_ucb = ucb
                best_k = k + 1                   


        query_set = sorted_ucb[:best_k]
        self.cost = 1 / len(query_set)
        return query_set
        # query_set = self.ucb.argsort()[-int(self .threshold*self.num_arms):][::-1]
        # self.cost = 1/len(query_set)


        # raise NotImplementedError
        # END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        # self.threshold = 1 - math.sqrt(2 * math.log(self.t) / self.horizon)
        # self.threshold *= self.eps
        # self.threshold = 1 - sigmoid(self.t)
        # self.eps = abs(0.685 - self.t/self.horizon)
        # self.eps = 1 - sigmoid(5*self.t / (self.horizon))
        self.t += 1
        logval = 2 + np.log(self.horizon) / np.log(10) 
        self.eps = max(0.05, 1 - sigmoid(self.t / (self.horizon /logval)))
        if reward == 1:
            self.relief *= self.eps
        self.num_pulls[arm_index] += 1
        self.total += reward - self.cost
        self.positive += reward
        self.empirical_mean[arm_index] = costly_emperical_mean(self.num_pulls[arm_index],self.empirical_mean[arm_index],reward,self.cost,self.relief)
        for i in range(self.num_arms):
            self.ucb[i] = ucb(self.t,self.num_pulls[i],self.empirical_mean[i],self.eps)

        # raise NotImplementedError
        #END EDITING HERE
