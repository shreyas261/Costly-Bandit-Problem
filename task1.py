"""
NOTE: You are only allowed to edit this file between the lines that say:
    # START EDITING HERE
    # END EDITING HERE

This file contains the base Algorithm class that all algorithms should inherit
from. Here are the method details:
    - __init__(self, num_arms, horizon): This method is called when the class
        is instantiated. Here, you can add any other member variables that you
        need in your algorithm.
    
    - give_pull(self): This method is called when the algorithm needs to
        select an arm to pull. The method should return the index of the arm
        that it wants to pull (0-indexed).
    
    - get_reward(self, arm_index, reward): This method is called just after the 
        give_pull method. The method should update the algorithm's internal
        state based on the arm that was pulled and the reward that was received.
        (The value of arm_index is the same as the one returned by give_pull.)

We have implemented the epsilon-greedy algorithm for you. You can use it as a
reference for implementing your own algorithms.
"""

import numpy as np
import math
# Hint: math.log is much faster than np.log for scalars

class Algorithm:
    def __init__(self, num_arms, horizon):
        self.num_arms = num_arms
        self.horizon = horizon
    
    def give_pull(self):
        raise NotImplementedError
    
    def get_reward(self, arm_index, reward):
        raise NotImplementedError

# Example implementation of Epsilon Greedy algorithm
class Eps_Greedy(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # Extra member variables to keep track of the state
        self.eps = 0.1
        self.counts = np.zeros(num_arms)
        self.values = np.zeros(num_arms)
    
    def give_pull(self):
        if np.random.random() < self.eps:
            return np.random.randint(self.num_arms)
        else:
            return np.argmax(self.values)
    
    def get_reward(self, arm_index, reward):
        self.counts[arm_index] += 1
        n = self.counts[arm_index]
        value = self.values[arm_index]
        new_value = ((n - 1) / n) * value + (1 / n) * reward
        self.values[arm_index] = new_value


# START EDITING HERE
# You can use this space to define any helper functions that you need
def KL(p, q):
    if p == 0:
        return -math.log((1 - q))
    if p == 1:
        return -math.log(q)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

def find_q(t, c, n, low, high):

    lt = math.log(t)
    llt = math.log(lt)
    rhs = (lt + c * llt) / n 
    mean_arm = low
    mid = low
    while high - low > 1e-3:
        mid = low + (high - low) / 2
        if KL(mean_arm, mid) > rhs:
            high = mid
        else:
            low = mid
    return mid
    


def sample(alp,bta):
    return np.random.beta(alp,bta,None)
# END EDITING HERE

class UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # START EDITING HERE
        self.ucb = np.zeros(num_arms)
        self.num_pulls = np.zeros(num_arms)
        self.mean_of_arms = np.zeros(num_arms)
        self.t = 0
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        for i in range(self.num_arms):
            if(self.num_pulls[i] == 0):
                return i
        return np.argmax(self.ucb)
        # raise NotImplementedError
        # END EDITING HERE  
        
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        self.t += 1
        self.num_pulls[arm_index] += 1
        n = self.num_pulls[arm_index]
        u = self.mean_of_arms[arm_index]
        self.mean_of_arms[arm_index] = ((n - 1) / n)*u + (1 / n)*reward
        for i in range(self.num_arms):
            if(self.num_pulls[i] != 0 and self.t >= self.num_arms):
                self.ucb[i] = self.mean_of_arms[i] + math.sqrt(2*math.log(self.t) / self.num_pulls[i])
        # raise NotImplementedError
        # END EDITING HERE


class KL_UCB(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        self.kl_ucb = np.zeros(num_arms)
        self.num_pulls = np.zeros(num_arms) 
        self.mean_of_arms = np.zeros(num_arms)
        self.t = 0
        self.c = 6
    
    def give_pull(self):
        for i in range(self.num_arms):
            if(self.num_pulls[i] == 0):
                return i
        return np.argmax(self.kl_ucb)
    
    def get_reward(self, arm_index, reward):     
        self.t += 1
        self.num_pulls[arm_index] += 1
        n = self.num_pulls[arm_index]
        u = self.mean_of_arms[arm_index]
        self.mean_of_arms[arm_index] = ((n - 1) / n) * u + (1 / n) * reward
        
        for i in range(self.num_arms):
            if(self.num_arms <= self.t): 
                self.kl_ucb[i] = find_q(self.t, self.c, self.num_pulls[i], self.mean_of_arms[i], 1.0)


class Thompson_Sampling(Algorithm):
    def __init__(self, num_arms, horizon):
        super().__init__(num_arms, horizon)
        # You can add any other variables you need here
        # START EDITING HERE
        self.success = np.zeros(num_arms)
        self.num_pulls = np.zeros(num_arms)
        self.x = np.zeros(num_arms)
        # END EDITING HERE
    
    def give_pull(self):
        # START EDITING HERE
        return np.argmax(self.x)
        # raise NotImplementedError
        # END EDITING HERE
    
    def get_reward(self, arm_index, reward):
        # START EDITING HERE
        self.num_pulls[arm_index] += 1
        self.success[arm_index] += reward
        
        for i in range(self.num_arms):
            self.x[i] = sample(self.success[i] + 1,self.num_pulls[i] - self.success[i] + 1)

        # raise NotImplementedError
        # END EDITING HERE

