/* Kernel sums for the partial informational correlation comparator (validation/c11/pic.py; docs/methods.md, G.8).
 *
 * For whitened data u (n rows, d columns, row-major), with bandwidth lam:
 *   kernel_sums writes, for every sample i,
 *       out[i] = sum_{j != i} exp(-|u_i - u_j|^2 / (2 lam^2)),
 *   the unnormalized Gaussian kernel density of Sharma (2000), Eq. 5, at sample i with the sample itself left
 *   out. Whitening by the sample covariance makes |u_i - u_j|^2 the Mahalanobis distance of Eq. 5; pic.py adds
 *   the normalizing constants. Exact pairwise sums, each pair once.
 *   row_log_sum returns log out[i] for one sample, computed relative to its nearest neighbour, for a sample so
 *   far from the others that every term of its sum underflows.
 */
#include <math.h>
#include <stddef.h>

void kernel_sums(const double *u, int n, int d, double lam, double *out)
{
    const double c = -0.5 / (lam * lam);
    for (int i = 0; i < n; i++)
        out[i] = 0.0;
    for (int i = 0; i < n; i++) {
        const double *ui = u + (size_t)i * d;
        double acc = 0.0;
        for (int j = i + 1; j < n; j++) {
            const double *uj = u + (size_t)j * d;
            double s = 0.0;
            for (int k = 0; k < d; k++) {
                double t = ui[k] - uj[k];
                s += t * t;
            }
            double e = exp(c * s);
            acc += e;
            out[j] += e;
        }
        out[i] += acc;
    }
}

static double dist2(const double *a, const double *b, int d)
{
    double s = 0.0;
    for (int k = 0; k < d; k++) {
        double t = a[k] - b[k];
        s += t * t;
    }
    return s;
}

double row_log_sum(const double *u, int n, int d, double lam, int i)
{
    const double c = -0.5 / (lam * lam);
    const double *ui = u + (size_t)i * d;
    double smin = INFINITY;
    for (int j = 0; j < n; j++)
        if (j != i) {
            double s = dist2(ui, u + (size_t)j * d, d);
            if (s < smin)
                smin = s;
        }
    double acc = 0.0;
    for (int j = 0; j < n; j++)
        if (j != i)
            acc += exp(c * (dist2(ui, u + (size_t)j * d, d) - smin));
    return c * smin + log(acc);
}
