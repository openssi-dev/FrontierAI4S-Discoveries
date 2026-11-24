/* Algebraic counterpart of compact_flux.py. No learned values or global state.
 * Compiled without fast-math; the Python fallback initializes missing critical points.
 * Grid finite differences follow FreeGS4E's local critical-point interpolation.
 */
#include <math.h>
#include <stdint.h>

int compact_geometry(const double *field, const double *values,
                     const double *radii, int64_t *centers, double *out) {
    const double dr=1.9/64.0, dz=4.4/64.0;
    double cp[3][3];
    int64_t next[3];
    for (int k=0;k<3;k++) {
        const double *v=field+25*k;
        double smallest=INFINITY, fr=0, fz=0;
        int bi=0,bj=0;
        for (int i=1;i<=3;i++) for (int j=1;j<=3;j++) {
            double r=(v[5*(i+1)+j]-v[5*(i-1)+j])/(2*dr);
            double z=(v[5*i+j+1]-v[5*i+j-1])/(2*dz);
            double norm=r*r+z*z;
            if (norm<smallest) { smallest=norm;bi=i;bj=j;fr=r;fz=z; }
        }
        if (!bi) return 0;
        double f=v[5*bi+bj];
        double rr=(v[5*(bi+1)+bj]-2*f+v[5*(bi-1)+bj])/(dr*dr);
        double zz=(v[5*bi+bj+1]-2*f+v[5*bi+bj-1])/(dz*dz);
        double rz=(v[5*(bi+1)+bj+1]+v[5*(bi-1)+bj-1]
                  -v[5*(bi-1)+bj+1]-v[5*(bi+1)+bj-1])/(2*dr*dz);
        double det=rr*zz-.25*rz*rz;
        if (!isfinite(det) || (k==0 ? det<=0 : det>=0)) return 0;
        double r=-(fr*zz-.5*rz*fz)/det;
        double z=-(fz*rr-.5*rz*fr)/det;
        if (fabs(r)>1.5*dr || fabs(z)>1.5*dz) return 0;
        next[k]=centers[k]+(bi-2)*65+(bj-2);
        cp[k][0]=.1+(next[k]/65)*dr+r;
        cp[k][1]=-2.2+(next[k]%65)*dz+z;
        cp[k][2]=f+.5*(fr*r+fz*z);
    }
    double level=.005*cp[0][2]+.995*fmax(cp[1][2],cp[2][2]);
    for (int i=0;i<32;i++) {
        double slope=values[32+i];
        if (fabs(slope)<=.002) slope=slope<0 ? -.002 : .002;
        double delta=(values[i]-level)/slope;
        delta=fmin(fmax(delta,-.06),.06);
        out[i]=radii[i]-delta;
    }
    out[39]=level;
    for (int k=0;k<3;k++) centers[k]=next[k];
    for (int k=1;k<3;k++) for (int j=0;j<2;j++) out[32+2*(k-1)+j]=cp[k][j];
    for (int j=0;j<3;j++) out[36+j]=cp[0][j];
    return 1;
}

/* Exact first core-flux crossing on each ray, on the fixed 65x65 grid. */
#include <math.h>
static double interp(const double *psi,double r,double z) {
    const double dr=1.9/64.,dz=4.4/64.;
    double x=(r-.1)/dr,y=(z+2.2)/dz;
    int i=(int)x,j=(int)y;
    if(i<0)i=0;if(i>63)i=63;if(j<0)j=0;if(j>63)j=63;
    double a=x-i,b=y-j;
    return (1-a)*((1-b)*psi[65*i+j]+b*psi[65*i+j+1])
          +a*((1-b)*psi[65*(i+1)+j]+b*psi[65*(i+1)+j+1]);
}
int radial_roots(const double *psi,const double *direction,double level,double *out) {
    int missing=0;
    if (!(interp(psi,.95,0.)>level)) return 32;
    for(int k=0;k<32;k++) {
        double ur=direction[2*k],uz=direction[2*k+1];
        double rlim=ur>0 ? 1.05/ur : (ur<0 ? -.85/ur : INFINITY);
        double zlim=uz>0 ? 2.2/uz : (uz<0 ? -2.2/uz : INFINITY);
        double limit=.999*fmin(rlim,zlim),lo=0.,hi=0.;
        int found=0;
        for(int j=1;j<=128;j++) {
            hi=limit*(double)j/128.;
            if(interp(psi,.95+hi*ur,hi*uz)<=level) {found=1;break;}
            lo=hi;
        }
        if(!found) {missing++;continue;}
        for(int j=0;j<10;j++) {
            double mid=.5*(lo+hi);
            if(interp(psi,.95+mid*ur,mid*uz)>level) lo=mid;else hi=mid;
        }
        out[k]=.5*(lo+hi);
    }
    return missing;
}
