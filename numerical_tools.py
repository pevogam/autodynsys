def pareto_optimal_dynsys(x, d):
    for n in range(x.shape[0]):
        for j in range(x.shape[1]):
            grad_rows = d.grad[n,:]
            grad_cols = d.grad[:,n]
            eq = f"dx_{j+1}{n+1} = %+.2f"
            for m in range(grad_rows.shape[0]):
                if m == n:
                    eq %= grad_rows[m,j]
                    continue
                # compensate for grad to guarantee pareto optimality
                x.grad[n,j] += grad_rows[m,j]
                eq += f" {-grad_rows[m,j]:+.2f}"
            for m in range(grad_cols.shape[0]):
                if m == n:
                    assert grad_rows[m,j] == grad_cols[m,j]
                    continue
                eq += f" {grad_cols[m,j]:+.2f}"
            eq += f" = {-x.grad[n,j]:+.2f}"
            print(eq)

def game_generalized_dynsys(x, d):
    for n in range(x.shape[0]):
        for j in range(x.shape[1]):
            grad_rows = d.grad[n,:]
            grad_cols = d.grad[:,n]
            eq = f"dx_{j+1}{n+1} = %+.2f"
            for m in range(grad_cols.shape[0]):
                if m == n:
                    eq %= grad_rows[m,j]
                    continue
                eq += f" {grad_cols[m,j]:+.2f}"
            eq += f" = {-x.grad[n,j]:+.2f}"
            print(eq)

#pareto_optimal_dynsys(x, d)
#game_generalized_dynsys(x, d)
