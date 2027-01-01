import numpy as np
import time


def naive_matmul(A, B):  # 朴素矩阵乘法
    m = A.shape[0]  # A的行数=C的行数
    k = A.shape[1]  # A的列数=B的行数
    n = B.shape[1]  # B的列数=C的列数
    C = np.zeros((m, n), dtype=int)
    for i in range(m):  # 第i行
        for j in range(n):  # 第j列
            acc = 0  # 累加器acc清零
            for t in range(k):  # 沿着第k个元素做点积
                acc += A[i][t] * B[t][j]
            C[i][j] = acc
    return C


A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[7, 8], [9, 10], [11, 12]])
C = naive_matmul(A, B)
print(A)
print(B)
print(C)
print(A @ B)
print(np.allclose(C, A @ B))  # 手写的三重for和np给的是否一样

#开始测试时间复杂度

for n in [2,4,8,16,32]:
    A=np.random.randint(0,10,(n,n))
    B=np.random.randint(0,10,(n,n))

    t0=time.perf_counter()#开始什么时间
    for i in range(100):
        C1= naive_matmul(A, B)
    t1=(time.perf_counter()-t0)/100#用了多长时间

    t0=time.perf_counter()
    for i in range(100):
        C2=A@B
    t2=(time.perf_counter()-t0)/100

    print("N=",n)
    print("手算耗时",round(t1*1000,3),"ms")#round(数字,3)保留3位小数
    print("numpy耗时",round(t2*1000,3),"ms")
    print("结果是否一致",np.allclose(C1, C2))
