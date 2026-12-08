/*
 * Mip-SSS in-pixel transmittance windows (M7). Shared by forward.cu and backward.cu.
 *
 * Scalar blending keeps one transmittance T per pixel. Here the transmittance left inside the pixel
 * is K Gaussian windows, each with a mass T, a centre c and a 2x2 covariance S. A window starts as
 * one of K equal parts of the pixel box (mass 1/K, the part's centre and variance). For a component
 * with screen mean mu, covariance Sigma, effective opacity o and degree nu, the window sees
 *
 *     alpha = o * sqrt(|Sigma| / |Sigma + S|) * (1 + d^T (Sigma + S)^-1 d / nu)^(-(nu + 2) / 2),   d = mu - c,
 *
 * i.e. the component integrated against the normalized window (exact for a Gaussian kernel; for
 * finite nu it is the same "Option A" form as the Mip-SSS 2D filter, with S in place of sI). The
 * window then loses the mass w = T * alpha and is re-fitted to the transmittance that is left, by
 * its mass, mean and covariance (moment matching with the Gaussian product formulas).
 *
 * Gradients: the window centre and covariance are treated as constants (as Gaussian Blending,
 * arXiv 2511.15102 App. B.1, does for its window), so the pixel is ordinary front-to-back blending
 * of these alphas and only alpha's own dependence on (mu, Sigma, o, nu) is differentiated.
 */

#ifndef CUDA_RASTERIZER_MIP_WINDOW_H_INCLUDED
#define CUDA_RASTERIZER_MIP_WINDOW_H_INCLUDED

#define WIN_MAX 4
#define WIN_VAR0 (1.0f / 12.0f)  // variance of a unit pixel box, px^2

struct WinState
{
	float T, cx, cy, s0, s1, s2;
	bool done;
};

struct WinStep
{
	float alpha;         // clamped to +-0.99 like SSS's alpha
	float G, coef;       // kernel value and sqrt(|Sigma| / |Sigma + S|)
	float base, ex, ey;  // d^T A^-1 d and A^-1 d, A = Sigma + S
	float A0, A1, A2, detA;
};

// K = 1: the pixel box; K = 2: left / right halves; K = 4: quadrants.
__forceinline__ __device__ void win_init(WinState* s, const int K, const float px, const float py)
{
	for (int k = 0; k < K; k++)
	{
		float ox = 0.0f, oy = 0.0f, vx = WIN_VAR0, vy = WIN_VAR0;
		if (K == 2)
		{
			ox = k == 0 ? -0.25f : 0.25f;
			vx = 1.0f / 48.0f;
		}
		else if (K == 4)
		{
			ox = (k & 1) ? 0.25f : -0.25f;
			oy = (k & 2) ? 0.25f : -0.25f;
			vx = vy = 1.0f / 48.0f;
		}
		s[k].T = 1.0f / K;
		s[k].cx = px + ox;
		s[k].cy = py + oy;
		s[k].s0 = vx;
		s[k].s1 = 0.0f;
		s[k].s2 = vy;
		s[k].done = false;
	}
}

// cov_o = (Sigma_xx, Sigma_xy, Sigma_yy, opacity), det = |Sigma|. False if the component is skipped.
__forceinline__ __device__ bool win_eval(const WinState& s, const float2 xy, const float4 cov_o, const float det,
	const float nu, const float neg, WinStep& o)
{
	o.A0 = cov_o.x + s.s0;
	o.A1 = cov_o.y + s.s1;
	o.A2 = cov_o.z + s.s2;
	o.detA = o.A0 * o.A2 - o.A1 * o.A1;
	if (!(o.detA > 0.0f))
		return false;
	const float dx = xy.x - s.cx, dy = xy.y - s.cy;
	o.ex = (o.A2 * dx - o.A1 * dy) / o.detA;
	o.ey = (o.A0 * dy - o.A1 * dx) / o.detA;
	o.base = dx * o.ex + dy * o.ey;
	if (!(o.base >= 0.0f))
		return false;
	o.coef = sqrtf(det / o.detA);
	o.G = powf(1.0f + o.base / nu, -(nu + 2.0f) * 0.5f);
	const float alpha = cov_o.w * neg * o.coef * o.G;
	o.alpha = alpha >= 0.0f ? min(0.99f, alpha) : max(-0.99f, alpha);
	return true;
}

// The window after losing w = T * alpha; mn = T - w is its new mass.
__forceinline__ __device__ void win_update(WinState& s, const float4 cov_o, const WinStep& o, const float w, const float mn)
{
	// mean of window x kernel relative to c: q = S A^-1 d; its covariance: P = S A^-1 Sigma
	const float qx = s.s0 * o.ex + s.s1 * o.ey, qy = s.s1 * o.ex + s.s2 * o.ey;
	const float k00 = (s.s0 * o.A2 - s.s1 * o.A1) / o.detA, k01 = (s.s1 * o.A0 - s.s0 * o.A1) / o.detA;
	const float k10 = (s.s1 * o.A2 - s.s2 * o.A1) / o.detA, k11 = (s.s2 * o.A0 - s.s1 * o.A1) / o.detA;
	const float p00 = k00 * cov_o.x + k01 * cov_o.y;
	const float p01 = k00 * cov_o.y + k01 * cov_o.z;
	const float p11 = k10 * cov_o.y + k11 * cov_o.z;
	const float cx = -w * qx / mn, cy = -w * qy / mn;
	const float n00 = max((s.T * s.s0 - w * (p00 + qx * qx)) / mn - cx * cx, 1e-9f);
	const float n11 = max((s.T * s.s2 - w * (p11 + qy * qy)) / mn - cy * cy, 1e-9f);
	float n01 = (s.T * s.s1 - w * (p01 + qx * qy)) / mn - cx * cy;
	const float lim = 0.999f * sqrtf(n00 * n11);
	n01 = max(min(n01, lim), -lim);
	s.cx += cx;
	s.cy += cy;
	s.s0 = n00;
	s.s1 = n01;
	s.s2 = n11;
	s.T = mn;
}

/*
 * Temporal window (motion blur, K = 1). The window is a Gaussian over (x, y, tau): mass T, centre
 * c = (cx, cy, ct), 3x3 covariance S; it starts as the pixel box times the exposure, tau uniform
 * on [-1/2, 1/2] (S = I / 12). A component has a screen velocity v (px over the exposure): its
 * mean at time tau is mu + v tau, so the window point (x, tau) sees it at z = x - v tau = A (x, tau),
 * A = [I2, -v]. alpha is the 2D window formula with centre A c and covariance A S A^T (win_eval).
 * Update, with B = S A^T (3x2) and M = Sigma + A S A^T: the removed part is the Gaussian product
 * of the window and the component seen through A, gain G = B M^-1, mean c + q, q = G d, covariance
 * S_p = S - G B^T; then mass, mean and covariance of what is left, as in win_update. S_p is built
 * from its tau column and S_p A^T = G Sigma, which is win_update's P = S A^-1 Sigma when v = 0, so
 * v = 0 for every component reproduces the K = 1 spatial window (tau decouples).
 * Gradients: c and S are constants; alpha depends on v through d = mu - A c (dd/dv = ct I) and
 * through M: dL/dv = ct dL/dmu - 2 (dL/dM) Bt, Bt = (sxt, syt) - stt v the tau row of B.
 */

struct TWinState
{
	float T, cx, cy, ct;
	float sxx, sxy, syy, sxt, syt, stt;
};

struct TWinStep
{
	WinStep o;                           // the 2D step of the window seen through A
	float bx0, bx1, by0, by1, bt0, bt1;  // B = S A^T
};

__forceinline__ __device__ void twin_init(TWinState& s, const float px, const float py)
{
	s.T = 1.0f;
	s.cx = px;
	s.cy = py;
	s.ct = 0.0f;
	s.sxx = s.syy = s.stt = WIN_VAR0;
	s.sxy = s.sxt = s.syt = 0.0f;
}

// As win_eval, for a component with velocity v. False if the component is skipped.
__forceinline__ __device__ bool twin_eval(const TWinState& s, const float2 xy, const float2 v, const float4 cov_o,
	const float det, const float nu, const float neg, TWinStep& t)
{
	t.bx0 = s.sxx - v.x * s.sxt;
	t.bx1 = s.sxy - v.y * s.sxt;
	t.by0 = s.sxy - v.x * s.syt;
	t.by1 = s.syy - v.y * s.syt;
	t.bt0 = s.sxt - v.x * s.stt;
	t.bt1 = s.syt - v.y * s.stt;
	WinState e;  // centre A c and covariance A S A^T
	e.cx = s.cx - v.x * s.ct;
	e.cy = s.cy - v.y * s.ct;
	e.s0 = t.bx0 - v.x * t.bt0;
	e.s1 = t.bx1 - v.x * t.bt1;
	e.s2 = t.by1 - v.y * t.bt1;
	return win_eval(e, xy, cov_o, det, nu, neg, t.o);
}

// The window after losing w = T * alpha; mn = T - w is its new mass.
__forceinline__ __device__ void twin_update(TWinState& s, const float2 v, const float4 cov_o, const TWinStep& t,
	const float w, const float mn)
{
	const WinStep& o = t.o;
	// q = G d = B M^-1 d, and the rows of G
	const float qx = t.bx0 * o.ex + t.bx1 * o.ey, qy = t.by0 * o.ex + t.by1 * o.ey, qt = t.bt0 * o.ex + t.bt1 * o.ey;
	const float gx0 = (t.bx0 * o.A2 - t.bx1 * o.A1) / o.detA, gx1 = (t.bx1 * o.A0 - t.bx0 * o.A1) / o.detA;
	const float gy0 = (t.by0 * o.A2 - t.by1 * o.A1) / o.detA, gy1 = (t.by1 * o.A0 - t.by0 * o.A1) / o.detA;
	const float gt0 = (t.bt0 * o.A2 - t.bt1 * o.A1) / o.detA, gt1 = (t.bt1 * o.A0 - t.bt0 * o.A1) / o.detA;
	// S_p: tau column S[:, t] - G Bt, then the spatial block from S_p A^T = G Sigma
	const float pxt = s.sxt - (gx0 * t.bt0 + gx1 * t.bt1);
	const float pyt = s.syt - (gy0 * t.bt0 + gy1 * t.bt1);
	const float ptt = s.stt - (gt0 * t.bt0 + gt1 * t.bt1);
	const float p00 = gx0 * cov_o.x + gx1 * cov_o.y + pxt * v.x;
	const float p01 = gx0 * cov_o.y + gx1 * cov_o.z + pxt * v.y;
	const float p11 = gy0 * cov_o.y + gy1 * cov_o.z + pyt * v.y;
	const float cx = -w * qx / mn, cy = -w * qy / mn, ct = -w * qt / mn;
	const float n00 = max((s.T * s.sxx - w * (p00 + qx * qx)) / mn - cx * cx, 1e-9f);
	const float n11 = max((s.T * s.syy - w * (p11 + qy * qy)) / mn - cy * cy, 1e-9f);
	const float ntt = max((s.T * s.stt - w * (ptt + qt * qt)) / mn - ct * ct, 1e-9f);
	float n01 = (s.T * s.sxy - w * (p01 + qx * qy)) / mn - cx * cy;
	float n0t = (s.T * s.sxt - w * (pxt + qx * qt)) / mn - cx * ct;
	float n1t = (s.T * s.syt - w * (pyt + qy * qt)) / mn - cy * ct;
	const float lim = 0.999f * sqrtf(n00 * n11);
	n01 = max(min(n01, lim), -lim);
	// the same clamp for tau against (x, y): st^T Sxy^-1 st <= 0.999^2 stt keeps S positive definite
	const float r = (n11 * n0t * n0t - 2.0f * n01 * n0t * n1t + n00 * n1t * n1t) / (n00 * n11 - n01 * n01);
	const float rlim = 0.999f * 0.999f * ntt;
	if (r > rlim)
	{
		const float f = sqrtf(rlim / r);
		n0t *= f;
		n1t *= f;
	}
	s.cx += cx;
	s.cy += cy;
	s.ct += ct;
	s.sxx = n00;
	s.sxy = n01;
	s.syy = n11;
	s.sxt = n0t;
	s.syt = n1t;
	s.stt = ntt;
	s.T = mn;
}

#endif
