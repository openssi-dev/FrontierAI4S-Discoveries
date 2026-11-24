/* Fixed virtual-circuit, current-tracking and vertical equations. No learned data. */
#include <math.h>
static double clip(double x,double a,double b) { return fmin(fmax(x,a),b); }

void flux_project(const double *obs,const int *keep,int n,const double *w,
                  const double *bias,int cols,double *coeff) {
    double ip=fmax(obs[512],100000.0);
    for (int j=0;j<cols;j++) coeff[j]=0;
    for (int i=0;i<n;i++) {
        double x=obs[keep[i]]/ip;
        for (int j=0;j<cols;j++) coeff[j]+=x*w[i*cols+j];
    }
    for (int j=0;j<cols;j++) coeff[j]+=bias[j];
}

void control_step(const double *obs,const double *y,const double *allk,
                  const double *target,const double *cfg,const double *p,
                  double *state,double *out) {
    /* cfg = R[11],L[121],Ilo[11],Ihi[11],Vlo[12],Vhi[12],boundary_gram[4][3],normal_projection[32].
       p = kshape,kzt,kip,kiip,kzp,kzd,kzi,ramp,tau,dmax,eclip,xgate,dzdi6,nx.
       state = Iref[11],ip_integral,zprev,z_integral,z_target,step,gap_integrals[2]. */
    const double dt=.0005;
    double b[38],x[11]={0},rate[11],track[11];
    const double *I=obs+500,*lo=cfg+132,*hi=cfg+143;
    for(int i=0;i<32;i++) b[i]=clip(target[i]-y[i],-p[10],p[10]);
    int mask=0;
    for(int k=0;k<2;k++) {
        int j=32+2*k;
        double er=target[j]-y[j],ez=target[j+1]-y[j+1];
        int ok=k<(int)p[13] && fabs(er)<p[11] && fabs(ez)<p[11];
        b[j]=ok?er:0; b[j+1]=ok?ez:0;
        if(ok) mask|=1<<k;
    }
    /* Slow two-gap correction; one shared gain, bounded state, reset per episode.
       p[14:17] = integral gain, correction cap, near-equilibrium gate. */
    double shape_error2=0;
    for(int i=0;i<32;i++) shape_error2+=(target[i]-y[i])*(target[i]-y[i]);
    int integrate=shape_error2/32<p[16]*p[16]
        && fabs(target[36]-y[36])<p[16] && fabs(target[37]-y[37])<p[16];
    for(int i=36;i<38;i++) {
        double error=target[i]-y[i];
        if(integrate) state[i-20]=clip(state[i-20]+dt*p[14]*error,-p[15],p[15]);
    }
    /* Bound the inherited model's equilibrium boundary response to the
       integral alone. The target/mask-dependent2x2Gram matrix is cached. */
    const double *Q=cfg+178+3*mask;
    double h0=state[16],h1=state[17];
    double boundary2=fmax(0.,Q[0]*h0*h0+2*Q[1]*h0*h1+Q[2]*h1*h1);
    double normal_error2=0.;
    for(int i=0;i<32;i++) {
        double normal_error=(target[i]-y[i])*cfg[190+i];
        normal_error2+=normal_error*normal_error;
    }
    /* One fitted allowance for every case. This surrogate margin reduces the
       integral as observed shape approaches tolerance; it is not a guarantee. */
    double budget=fmin(p[17],fmax(0.,p[19]-p[18]-sqrt(normal_error2/32.)));
    if(boundary2>budget*budget) {
        double scale=budget/sqrt(boundary2);
        state[16]*=scale;state[17]*=scale;
    }
    for(int i=36;i<38;i++)
        b[i]=clip(clip(target[i]-y[i],-p[10],p[10])+state[i-20],-p[10],p[10]);
    const double *K=allk+mask*11*38;
    for(int i=0;i<11;i++) for(int j=0;j<38;j++) x[i]+=K[i*38+j]*b[j];
    if(state[15]==0) for(int i=0;i<11;i++) state[i]=I[i];
    double ramp=fmin(1.,(state[15]+1.)/fmax(1.,p[7]));
    double ip=obs[512],iperr=obs[583]-ip;
    state[11]+=iperr*dt;
    rate[0]=p[2]*iperr+p[3]*state[11];
    for(int i=1;i<11;i++) rate[i]=p[0]*ramp*x[i-1];
    state[14]+=p[1]*ramp*p[12]*x[10]*dt;
    for(int i=0;i<11;i++) {
        double commanded=clip(state[i]+rate[i]*dt,lo[i],hi[i]);
        double updated=clip(commanded,I[i]-p[9],I[i]+p[9]);
        /* The moving-window adjustment is anti-windup state correction,
           not a requested current derivative. Differentiating it can turn
           measured-current motion/noise into reinforcing voltage pulses. */
        track[i]=(commanded-state[i])/dt+(updated-I[i])/p[8];
        state[i]=updated;
    }
    for(int i=0;i<11;i++) {
        double v=cfg[i]*I[i];
        for(int j=0;j<11;j++) v+=cfg[11+11*i+j]*track[j];
        out[i]=v;
    }
    double zipv=isnan(state[12])?0:(y[38]-state[12])/dt*ip;
    state[12]=y[38];
    double err=(state[14]-y[38])*ip;
    state[13]+=err*dt;
    out[11]=p[4]*err+p[5]*zipv+p[6]*state[13];
    state[15]+=1;
    for(int i=0;i<12;i++) out[i]=clip(isfinite(out[i])?out[i]:0,cfg[154+i],cfg[166+i]);
}
