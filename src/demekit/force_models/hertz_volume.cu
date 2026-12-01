// demekit contact model "hertz_volume" (solver.contact_model: hertz_volume; user decision 2026-12-01): hertz_rstar.cu
// for sphere contacts, plus an energy-conserving overlap-volume law for mesh-mesh and mesh-plane contacts of CONVEX
// meshes (one patch per mesh, DEME's default).
//
// Why: DEME 3.0.19's mesh-mesh contact takes the deepest submerged vertex of a whole triangle as the depth (166-280 nm
// where the true overlap was 2 nm) and a face normal as the direction; the force field is not conservative (KE ratio
// 0.82-1.29 in frictionless, undamped, rotation-locked collisions; 0.76-1.16 even at dt -> 0). Diagnosis 2026-12-01.
//
// Mesh contacts here ignore DEME's voted depth/normal/area and recompute the exact geometry of the two convex
// polyhedra (Feng-type volume-based contact):
//   V   = overlap volume of A and B,  S = int_{dA in B} n_A dS = dV/dx_A,  M = int_{dA in B} x x n_A dS = dV/dtheta_A
//   elastic force on A  F = -U'(V) S,  U'(V) = (2/3) E* R*^(-3/4) (2/pi)^(5/4) V^(1/4)
//   (Hertz-matched: for two spheres V = (pi/2) R* delta^2 and |S| = pi R* delta give F = (4/3) E* R*^(1/2) delta^(3/2))
//   R* from the volume-equivalent radii of the meshes (a plane: R* = r_A); direction B2A = -S/|S|;
//   contact point on the force line with p x F closest to the torque -U'(V) M (the twist couple about the line, which
//   DEME cannot apply, is dropped: energy error 0.03-0.1 % per collision offline); contact radius a = sqrt(|S| / pi)
//   for DEME's CoR damping and Mindlin friction (as in hertz_rstar.cu); overlapDepth reports the sphere-equivalent
//   depth sqrt(2 V / (pi R*)), overlapArea |S|.
// The geometry is clipping: each triangle of A clipped by every face plane of B gives the pieces of dA inside B (and
// vice versa); V = (flux_A + flux_B) / 3 with flux = sum (centroid . vector area). A plane wall: A's triangles clipped
// by the wall plane, V = (flux_A + d |S|) / 3 with d the plane offset. Coordinates are float, relative to a point near
// the contact (cancellation in V stays small); sums in double.

// Material properties (needed by the mesh geometry block too)
float E_cnt, G_cnt, CoR_cnt, mu_cnt, Crr_cnt;
{
    float E_A = E[bodyAMatType];
    float nu_A = nu[bodyAMatType];
    float E_B = E[bodyBMatType];
    float nu_B = nu[bodyBMatType];
    matProxy2ContactParam<float>(E_cnt, G_cnt, E_A, nu_A, E_B, nu_B);
    CoR_cnt = CoR[bodyAMatType][bodyBMatType];
    mu_cnt = mu[bodyAMatType][bodyBMatType];
    Crr_cnt = Crr[bodyAMatType][bodyBMatType];
}

bool dk_mesh = false;  // contact handled by the overlap-volume law
float dk_Fel = 0.f;    // elastic normal force magnitude
float dk_a = 0.f;      // contact radius sqrt(|S| / pi)
if constexpr (CONTACT_TYPE == deme::TRIANGLE_TRIANGLE_CONTACT || CONTACT_TYPE == deme::TRIANGLE_ANALYTICAL_CONTACT) {
    dk_mesh = true;
    constexpr bool dk_plane = (CONTACT_TYPE == deme::TRIANGLE_ANALYTICAL_CONTACT);
    // triangles of a mesh owner are contiguous and ownerTriMesh is non-decreasing over [0, nTriGM)
    auto dk_range = [&](deme::bodyID_t owner, deme::bodyID_t& t0, deme::bodyID_t& t1) {
        deme::bodyID_t lo = 0, hi = simParams->nTriGM;
        while (lo < hi) {
            const deme::bodyID_t mid = lo + (hi - lo) / 2;
            if (granData->ownerTriMesh[mid] < owner)
                lo = mid + 1;
            else
                hi = mid;
        }
        t0 = lo;
        hi = simParams->nTriGM;
        while (lo < hi) {
            const deme::bodyID_t mid = lo + (hi - lo) / 2;
            if (granData->ownerTriMesh[mid] <= owner)
                lo = mid + 1;
            else
                hi = mid;
        }
        t1 = lo;
    };
    // vertex k of triangle t, rotated by Q and shifted by off (world, relative to the reference point)
    auto dk_vtx = [&](deme::bodyID_t t, int k, const float4& Q, const float3& off) -> float3 {
        float3 r = (k == 0) ? granData->relPosNode1[t] : ((k == 1) ? granData->relPosNode2[t] : granData->relPosNode3[t]);
        applyOriQToVector3(r, Q);
        return r + off;
    };
    // volume-equivalent radius of a mesh (body frame, relative to its centre of mass)
    auto dk_radius = [&](deme::bodyID_t t0, deme::bodyID_t t1) -> float {
        double v6 = 0.0;
        for (deme::bodyID_t t = t0; t < t1; t++) {
            const float3 a = granData->relPosNode1[t], b = granData->relPosNode2[t], c = granData->relPosNode3[t];
            v6 += (double)dot(a, cross(b, c));
        }
        return (float)cbrt(fabs(v6) / 6.0 * 3.0 / (4.0 * deme::PI));
    };

    deme::bodyID_t a0, a1;
    dk_range(ownerA, a0, a1);
    const float rA = dk_radius(a0, a1);

    // reference point near the contact; offsets of the owners from it
    double3 O;
    float3 nP = B2A;  // plane wall: DEME's normal is the plane's (B to A)
    double dP = 0.0;  // plane offset along nP from O
    deme::bodyID_t b0 = 0, b1 = 0;
    float rB = 0.f;
    if constexpr (dk_plane) {
        const double3 nd = to_double3(nP);
        O = AOwnerPos - nd * dot(AOwnerPos - bodyBPos, nd);  // foot of A's centre on the plane
        dP = 0.0;
    } else {
        dk_range(ownerB, b0, b1);
        rB = dk_radius(b0, b1);
        O = AOwnerPos + (BOwnerPos - AOwnerPos) * (double)(rA / (rA + rB));
    }
    const float3 offA = to_float3(AOwnerPos - O);
    const float3 offB = to_float3(BOwnerPos - O);

    // planes of the clipping mesh (cached when small)
    constexpr int DK_MAXP = 64;
    float4 dk_pl[DK_MAXP];
    auto dk_plane_of = [&](deme::bodyID_t t, const float4& Q, const float3& off) -> float4 {
        const float3 p0 = dk_vtx(t, 0, Q, off), p1 = dk_vtx(t, 1, Q, off), p2 = dk_vtx(t, 2, Q, off);
        float3 n = cross(p1 - p0, p2 - p0);
        const float l = length(n);
        if (l <= 0.f)
            return make_float4(0.f, 0.f, 0.f, 1e30f);  // degenerate: never clips
        n = n / l;
        return make_float4(n.x, n.y, n.z, dot(n, p0));
    };

    // pieces of mesh X (triangles x0..x1) inside the planes of mesh Y (or the plane wall)
    auto dk_accumulate = [&](deme::bodyID_t x0, deme::bodyID_t x1, const float4& QX, const float3& offX,
                             deme::bodyID_t y0, deme::bodyID_t y1, const float4& QY, const float3& offY,
                             double3& S, double3& M, double& flux, double& area, double3& cmom) {
        const int np = dk_plane ? 1 : (int)(y1 - y0);
        if (!dk_plane) {
            for (int s = 0; s < np && s < DK_MAXP; s++)
                dk_pl[s] = dk_plane_of(y0 + s, QY, offY);
        } else {
            dk_pl[0] = make_float4(nP.x, nP.y, nP.z, (float)dP);
        }
        constexpr int NV = 48;
        float3 P[NV], Q[NV];
        for (deme::bodyID_t t = x0; t < x1; t++) {
            int n = 3;
            P[0] = dk_vtx(t, 0, QX, offX);
            P[1] = dk_vtx(t, 1, QX, offX);
            P[2] = dk_vtx(t, 2, QX, offX);
            for (int s = 0; s < np && n >= 3; s++) {
                const float4 pl = (s < DK_MAXP) ? dk_pl[s] : dk_plane_of(y0 + s, QY, offY);
                const float3 pn = make_float3(pl.x, pl.y, pl.z);
                int m = 0;
                for (int i = 0; i < n; i++) {
                    const int j = (i + 1 == n) ? 0 : i + 1;
                    const float si = dot(pn, P[i]) - pl.w, sj = dot(pn, P[j]) - pl.w;
                    if (si <= 0.f && m < NV)
                        Q[m++] = P[i];
                    if ((si <= 0.f) != (sj <= 0.f) && m < NV)
                        Q[m++] = P[i] + (P[j] - P[i]) * (si / (si - sj));
                }
                n = m;
                for (int i = 0; i < n; i++)
                    P[i] = Q[i];
            }
            if (n < 3)
                continue;
            double3 va = make_double3(0, 0, 0), mom = make_double3(0, 0, 0);
            double A = 0.0;
            const double3 c0 = to_double3(P[0]);
            for (int i = 1; i + 1 < n; i++) {
                const double3 pi = to_double3(P[i]), pj = to_double3(P[i + 1]);
                const double3 tv = cross(pi - c0, pj - c0) * 0.5;
                const double ta = sqrt(dot(tv, tv));
                va = va + tv;
                A += ta;
                mom = mom + (c0 + pi + pj) * (ta / 3.0);
            }
            if (A <= 0.0)
                continue;
            const double3 cen = mom / A;
            S = S + va;
            M = M + cross(cen, va);
            flux += dot(cen, va);
            area += A;
            cmom = cmom + cen * A;
        }
    };

    double3 SA = make_double3(0, 0, 0), MA = make_double3(0, 0, 0), cA = make_double3(0, 0, 0);
    double fluxA = 0.0, areaA = 0.0;
    dk_accumulate(a0, a1, AOriQ, offA, b0, b1, BOriQ, offB, SA, MA, fluxA, areaA, cA);
    const double Sabs = sqrt(dot(SA, SA));
    double Vol = 0.0;
    if constexpr (dk_plane) {
        Vol = (fluxA + dP * Sabs) / 3.0;
    } else {
        double3 SB = make_double3(0, 0, 0), MB = make_double3(0, 0, 0), cB = make_double3(0, 0, 0);
        double fluxB = 0.0, areaB = 0.0;
        if (Sabs > 0.0)
            dk_accumulate(b0, b1, BOriQ, offB, a0, a1, AOriQ, offA, SB, MB, fluxB, areaB, cB);
        Vol = (fluxA + fluxB) / 3.0;
    }
    if (Vol > 0.0 && Sabs > 0.0 && areaA > 0.0) {
        const double Rs = dk_plane ? (double)rA : (double)rA * rB / ((double)rA + rB);
        const double g = (2.0 / 3.0) * (double)E_cnt * pow(Rs, -0.75) * pow(2.0 / deme::PI, 1.25) * pow(Vol, 0.25);
        const double3 nB2A = SA * (-1.0 / Sabs);
        B2A = to_float3(nB2A);
        dk_Fel = (float)(g * Sabs);
        dk_a = (float)sqrt(Sabs / deme::PI);
        overlapDepth = sqrt(2.0 * Vol / (deme::PI * Rs));
        overlapArea = Sabs;
        // contact point: on the force line F = g |S| nB2A with p x F closest to tau = -g M (about O); then moved along
        // the line to the plane through the area centroid of dA in B
        const double3 Fv = nB2A * (g * Sabs);
        const double3 tau = MA * (-g);
        double3 p = cross(Fv, tau) / dot(Fv, Fv);
        const double3 cc = cA / areaA;
        p = p + nB2A * dot(cc - p, nB2A);
        contactPnt = O + p;
        locCPA = to_float3(contactPnt - AOwnerPos);
        locCPB = to_float3(contactPnt - BOwnerPos);
        applyOriQToVector3(locCPA, make_float4(-AOriQ.x, -AOriQ.y, -AOriQ.z, AOriQ.w));
        applyOriQToVector3(locCPB, make_float4(-BOriQ.x, -BOriQ.y, -BOriQ.z, BOriQ.w));
    } else {
        overlapDepth = -1.0;  // no overlap: the history is cleared below
    }
}

// No need to do any contact force calculation if no contact. And it can happen,
// when we added extra contact margins
if (overlapDepth > 0) {
    // We also need the relative velocity between A and B in global frame to use in the damping terms
    // To get that, we need contact points' rotational velocity in GLOBAL frame
    // This is local rotational velocity (the portion of linear vel contributed by rotation)
    float3 rotVelCPA = cross(ARotVel, locCPA);
    float3 rotVelCPB = cross(BRotVel, locCPB);
    applyOriQToVector3(rotVelCPA, AOriQ);
    applyOriQToVector3(rotVelCPB, BOriQ);

    // A few re-usables
    float mass_eff, beta, cnt_rad;
    float3 vrel_tan;
    float3 delta_tan = make_float3(delta_tan_x, delta_tan_y, delta_tan_z);

    // Normal force part
    {
        // The (total) relative linear velocity of A relative to B
        const float3 velB2A = (ALinVel + rotVelCPA) - (BLinVel + rotVelCPB);
        const float projection = dot(velB2A, B2A);
        vrel_tan = velB2A - projection * B2A;

        // Now we already have sufficient info to update contact history
        {
            delta_tan += ts * vrel_tan;
            const float disp_proj = dot(delta_tan, B2A);
            delta_tan -= disp_proj * B2A;
            delta_time += ts;
        }

        mass_eff = (AOwnerMass * BOwnerMass) / (AOwnerMass + BOwnerMass);

        // Contact radius: mesh contacts sqrt(|S| / pi); Hertz a = sqrt(R* delta) when a sphere is involved
        if (dk_mesh) {
            cnt_rad = dk_a;
        } else {
            const bool sphA = ARadius < 0.5f * DEME_HUGE_FLOAT, sphB = BRadius < 0.5f * DEME_HUGE_FLOAT;
            if (sphA || sphB) {
                const float R_star = 1.f / ((sphA ? 1.f / ARadius : 0.f) + (sphB ? 1.f / BRadius : 0.f));
                cnt_rad = sqrtf(R_star * (float)overlapDepth);
            } else {
                cnt_rad = sqrtf((float)overlapArea / deme::PI);
            }
        }
        const float Sn = 2.f * E_cnt * cnt_rad;

        const float loge = (CoR_cnt < DEME_TINY_FLOAT) ? log(DEME_TINY_FLOAT) : log(CoR_cnt);
        beta = loge / sqrt(loge * loge + deme::PI_SQUARED);

        const float k_n = (2.f / 3.f) * Sn;
        const float gamma_n = (2.f * sqrtf(5.f / 6.f)) * beta * sqrtf(Sn * mass_eff);

        const float f_el = dk_mesh ? dk_Fel : k_n * (float)overlapDepth;
        force += (f_el + gamma_n * projection) * B2A;
    }

    // Rolling resistance part
    if (Crr_cnt > 0.f) {
        // Figure out if we should apply rolling resistance force
        bool should_add_rolling_resistance = true;
        {
            // Use geometric equivalence R_eff ≈ cnt_rad^2 / overlapDepth
            const float R_eff = (cnt_rad * cnt_rad) / overlapDepth;

            const float kn_simple = (4.f / 3.f) * E_cnt * sqrtf(R_eff);
            const float gn_simple = -2.f * sqrtf((5.f / 3.f) * mass_eff * E_cnt) * beta * powf(R_eff, 0.25f);

            const float d_coeff = gn_simple / (2.f * sqrtf(kn_simple * mass_eff));

            if (d_coeff < 1.f) {
                float t_collision = deme::PI * sqrtf(mass_eff / (kn_simple * (1.f - d_coeff * d_coeff)));
                if (delta_time <= t_collision) {
                    should_add_rolling_resistance = false;
                }
            }
        }
        // If should, then compute it (using Schwartz model)
        if (should_add_rolling_resistance) {
            const float3 v_rot = rotVelCPB - rotVelCPA;
            const float v_rot_mag = length(v_rot);
            if (v_rot_mag > DEME_TINY_FLOAT) {
                torque_only_force = (v_rot / v_rot_mag) * (Crr_cnt * length(force));
            }
        }
    }

    // Tangential force part
    if (mu_cnt > 0.f) {
        const float kt = 8.f * G_cnt * cnt_rad;
        const float gt = -2.f * sqrtf(5.f / 3.f) * beta * sqrtf(mass_eff * kt);
        float3 tangent_force = -kt * delta_tan - gt * vrel_tan;
        const float ft = length(tangent_force);
        if (ft > DEME_TINY_FLOAT) {
            // Reverse-engineer to get tangential displacement
            const float ft_max = length(force) * mu_cnt;
            if (ft > ft_max) {
                tangent_force = (ft_max / ft) * tangent_force;
                delta_tan = (tangent_force + gt * vrel_tan) / (-kt);
            }
        } else {
            tangent_force = make_float3(0, 0, 0);
        }
        force += tangent_force;
    }

    // Finally, make sure we update those wildcards (in this case, contact history)
    delta_tan_x = delta_tan.x;
    delta_tan_y = delta_tan.y;
    delta_tan_z = delta_tan.z;
} else {
    // No physical contact: clear the contact history
    delta_time = 0;
    delta_tan_x = 0;
    delta_tan_y = 0;
    delta_tan_z = 0;
}
