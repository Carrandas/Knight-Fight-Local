// windowed-sinc reading of a stereo recording at fractional positions; used by orch_sampler.py when orch_fast.dll exists (same result as the numpy version)
extern "C" __declspec(dllexport) void rd(const float* x,const double* pos,long long n,const float* tab,int taps,int ph,float* o){
  for(long long k=0;k<n;k++){ long long i=(long long)pos[k]; int f=(int)((pos[k]-i)*ph+.5); const float* w=tab+(long long)f*taps; const float* s=x+2*(i-(taps/2-1)); float a=0,b=0;
    for(int j=0;j<taps;j++){ a+=w[j]*s[2*j]; b+=w[j]*s[2*j+1]; } o[2*k]=a; o[2*k+1]=b; } }
