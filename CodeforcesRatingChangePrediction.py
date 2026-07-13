import numpy as np
import matplotlib.pyplot as plt
import copy, math

#-----------------------Imports--------------------

#We are implementing the multi-feature linear regression in this code 
#The multi-feature linear regression we are using prev-rating, total que solve, no_of_que_not_solve, pannelty, precentile rank (your rank/totla prticepnt)

X_train = np.array([[1382,8,0,((37261-1)/37261)*100], 
                    [1090,2,6,((37261-16717)/37261)*100], 
                    [1878,5,1,((30180-90)/30180)*100],  
                    [1113,3,3,((30180-2422)/30180)*100],  
                    [1003,1,5,((30180-12973)/30180)*100],  
                    [890,0,6,((30180-12899)/30180)*100], 
                    [3842,4,3,((1381-6)/1381)*100],
                    [3094,6,1,92.71812],
                    [1311,1,6,55.41472],
                    [947,5,3,76.48645],
                    [2579,4,2,88.02864],
                    [1225,4,5,12.53627],
                    [1473,6,2,84.65928],
                    [3407,6,1,93.18353],
                    [2928,4,4,74.2854],
                    [1795,2,2,85.66554],
                    [2972,2,7,49.45685],
                    [2791,7,0,99.9964],
                    [3691,1,3,24.62458],
                    [1248,9,0,99.27044],
                    [2596,1,3,23.98342],
                    []])
y_train = np.array([1739, 1029, 2102, 1268, 961, 794, 3777, 3097,1317,962,2585,1220,])

#------------------------Data for model trannig ----------------------------------

b_int = 0
w_int = np.zeros(4)

def Rating_Cnahge_Predictor (previous_rating, total_Number_Of_Question_in_the_contest, No_Question_You_Solved, Pannelty, Your_Rank, Total_Particepent):
    
