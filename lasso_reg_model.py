import numpy as np
class Lasso_regression:
  def __init__(self,learning_rate,no_of_iteration,lambda_parameter):
    self.learning_rate=learning_rate
    self.no_of_iteration=no_of_iteration
    self.lambda_parameter=lambda_parameter  

  def fit(self,x,y):
    self.m,self.n=x.shape()
    self.w=np.zeros(self.n)
    self.b=0
    self.x=x
    self.y=y

    for i in range(self.no_of_iterations):
      self.update_weight()

  def update_weight(self):
    y_prediction=self.predict(self.x)

    dw=np.zeros(self.n)
    for i in range(self.n):
      if(self.w[i]>0):
        dw[i]=(-2*((self.x[:,i]).dot(self.y-y_prediction))+self.lambda_parameter)/self.m
      else:
        dw[i]=(-2*((self.x[:,i]).dot(self.y-y_prediction))-self.lambda_parameter)/self.m
    db=-2*(np.sum(self.y-y_prediction))/self.m
    self.w=self.w-self.learning_rate*dw
    self.b=self.b-self.learning_rate*db

  def predict(self,x):
    return x.dot(self.w)+self.b
