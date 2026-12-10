// demekit contact model "thornton" (solver.contact_model: thornton; user decision 2026-11-20): hertz_rstar.cu with
// Thornton's (1997) elastic - perfectly plastic normal law. Notation: E* and R* as in hertz_rstar.cu, py = limiting
// contact pressure of the pair (material property plastic_py, the smaller of the two materials; a material without
// plastic.py gets DEME_HUGE_FLOAT and stays elastic), delta_max = largest overlap this contact has seen.
//
//   yield:      a_y = pi py R* / (2 E*),  delta_y = a_y^2 / R*,  F_y = (4/3) E* a_y^3 / R*
//   pressing past delta_max (the envelope):
//               delta <= delta_y : Hertz, exactly the arithmetic of hertz_rstar.cu (py = infinity reproduces "hertz")
//               delta >  delta_y : F = F_y + pi py R* (delta - delta_y)        (tangent pi py R* = Hertz's at delta_y)
//   below delta_max (unloading and reloading), when delta_max > delta_y:
//               F_max = envelope force at delta_max, a_p = sqrt(R* delta_max)  (= Thornton's (2F_max + F_y)/(2 pi py))
//               R_p = 4 E* a_p^3 / (3 F_max),  delta_p = delta_max - 3 F_max / (4 E* a_p)
//               F = (4/3) E* a^3 / R_p with a = sqrt(R_p (delta - delta_p)) for delta > delta_p, else 0
//
// Contact radius a (Mindlin friction 8 G* a, damping): sqrt(R* delta) on the envelope, the unloading a below it.
// Normal damping uses the tangent stiffness of the branch in use (2 E* a elastic, pi py R* plastic), with DEME's
// CoR-based ratio. Between delta_p and zero overlap the force and the tangential history are zero but delta_max is
// kept; at zero overlap DEME drops the contact and all history. Contacts without a sphere stay elastic (area-based a).
// No tensile cut-off, as in hertz_rstar.cu.
// Owner wildcards restart_* (2026-12-10) are how run.py --restart gives a saved contact its history back: DEME
// 3.0.19 loses contact wildcards loaded with SetExistingContactWildcards at the first step, so each particle
// carries one of its contacts per time step, named by restart_partner = the other owner's number + 1 (0: none),
// and the contact takes the values over (run.give_back_history). They are zero in any other run and play no part
// in the law.

if (overlapDepth > 0) {
    // Material properties
    float E_cnt, G_cnt, CoR_cnt, mu_cnt, Crr_cnt, py_cnt;
    {
        // E and nu are associated with each material, so obtain them this way
        float E_A = E[bodyAMatType];
        float nu_A = nu[bodyAMatType];
        float E_B = E[bodyBMatType];
        float nu_B = nu[bodyBMatType];
        matProxy2ContactParam<float>(E_cnt, G_cnt, E_A, nu_A, E_B, nu_B);
        // CoR, mu and Crr are pair-wise, so obtain them this way
        CoR_cnt = CoR[bodyAMatType][bodyBMatType];
        mu_cnt = mu[bodyAMatType][bodyBMatType];
        Crr_cnt = Crr[bodyAMatType][bodyBMatType];
        // limiting contact pressure: the softer material yields
        py_cnt = fminf(plastic_py[bodyAMatType], plastic_py[bodyBMatType]);
    }

    // --restart: take the saved history over from the particle that carries it for this contact (see the top)
    {
        const bool fromA = restart_partner[AOwner] == (float)(BOwner + 1);
        if (fromA || restart_partner[BOwner] == (float)(AOwner + 1)) {
            const deme::bodyID_t carrier = fromA ? AOwner : BOwner;
            delta_max = restart_dmax[carrier];
            delta_time = restart_time[carrier];
            delta_tan_x = restart_tan_x[carrier];
            delta_tan_y = restart_tan_y[carrier];
            delta_tan_z = restart_tan_z[carrier];
        }
    }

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

        // Contact radius: Hertz a = sqrt(R* delta) when at least one side is a sphere, else DEME's area-based one
        const bool sphA = ARadius < 0.5f * DEME_HUGE_FLOAT, sphB = BRadius < 0.5f * DEME_HUGE_FLOAT;
        float R_star = 0.f;
        if (sphA || sphB) {
            R_star = 1.f / ((sphA ? 1.f / ARadius : 0.f) + (sphB ? 1.f / BRadius : 0.f));
            cnt_rad = sqrtf(R_star * (float)overlapDepth);
        } else {
            cnt_rad = sqrtf((float)overlapArea / deme::PI);
        }
        float Sn = 2.f * E_cnt * cnt_rad;  // tangent normal stiffness of the branch in use
        const float k_n = (2.f / 3.f) * Sn;
        double f_spring = k_n * overlapDepth;  // Hertz; replaced below once this contact has yielded

        if ((sphA || sphB) && py_cnt < 0.5f * DEME_HUGE_FLOAT) {
            const float a_y = deme::PI * py_cnt * R_star / (2.f * E_cnt);
            const float delta_y = a_y * a_y / R_star;
            const float d_max = fmaxf(delta_max, (float)overlapDepth);
            if (d_max > delta_y) {
                const float k_p = deme::PI * py_cnt * R_star;  // plastic tangent stiffness
                const float F_y = (4.f / 3.f) * E_cnt * a_y * a_y * a_y / R_star;
                const float F_max = F_y + k_p * (d_max - delta_y);
                if ((float)overlapDepth >= delta_max) {
                    // pressing past the old maximum: plastic envelope, cnt_rad stays sqrt(R* delta)
                    Sn = k_p;
                    f_spring = F_max;
                } else {
                    // unloading / reloading on the Hertz curve of radius R_p from the residual overlap delta_p
                    const float a_p = sqrtf(R_star * d_max);
                    const float R_p = 4.f * E_cnt * a_p * a_p * a_p / (3.f * F_max);
                    const float delta_p = d_max - 3.f * F_max / (4.f * E_cnt * a_p);
                    const float s = (float)overlapDepth - delta_p;
                    if (s > 0.f) {
                        cnt_rad = sqrtf(R_p * s);
                        Sn = 2.f * E_cnt * cnt_rad;
                        f_spring = (4.f / 3.f) * E_cnt * cnt_rad * cnt_rad * cnt_rad / R_p;
                    } else {
                        // inside the dent left by the plastic flow: no force, no tangential spring
                        cnt_rad = 0.f;
                        Sn = 0.f;
                        f_spring = 0.;
                        delta_tan = make_float3(0, 0, 0);
                        delta_time = 0;
                    }
                }
            }
            delta_max = d_max;
        }

        const float loge = (CoR_cnt < DEME_TINY_FLOAT) ? log(DEME_TINY_FLOAT) : log(CoR_cnt);
        beta = loge / sqrt(loge * loge + deme::PI_SQUARED);

        const float gamma_n = (2.f * sqrtf(5.f / 6.f)) * beta * sqrtf(Sn * mass_eff);

        force += (f_spring + gamma_n * projection) * B2A;
    }

    // Rolling resistance part (needs a contact radius; zero inside the plastic dent)
    if (Crr_cnt > 0.f && cnt_rad > 0.f) {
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
            // Tangential velocity (only rolling contribution) of B relative to A, at contact point, in global
            const float3 v_rot = rotVelCPB - rotVelCPA;
            // This v_rot is only used for identifying resistance direction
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
        // Use force to collect tangent_force
        force += tangent_force;
    }

    // Finally, make sure we update those wildcards (in this case, contact history)
    delta_tan_x = delta_tan.x;
    delta_tan_y = delta_tan.y;
    delta_tan_z = delta_tan.z;
} else {
    // No physical contact: clear the contact history (DEME also clears it once the contact is no longer detected)
    delta_time = 0;
    delta_tan_x = 0;
    delta_tan_y = 0;
    delta_tan_z = 0;
    delta_max = 0;
}
