from fractions import Fraction as F
from math import ceil
y=F(2); d=F(1,1000)
for i in range(10000):
 a=i*d; b=a+d; H=b/(1+a*a)**2; L=y-F(1,100)
 assert L>H
 M=(1+(b+H)/(L-H))/(1+a*a)**2
 assert M*d<F(1,100)
 y-=F(ceil(M*d*10**9),10**9)
assert y>F(32,100)
assert (1+F(1,199))/(3*10**3)+F(1000,199)/(2*10**2)<F(26,1000)
print(y)
