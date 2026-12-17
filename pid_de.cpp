#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include <omp.h>
using namespace std;
using PID=array<double,3>;
// Модель объекта управления в канонической форме пространства состояний.
struct Model {
 int n; vector<double> a,b; int steps; double h;
 Model(const char* path,int N):steps(N),h(10.0/N){
  ifstream f(path); int m; double lead;
  if(!(f>>n)||n<2||n>100) throw runtime_error("Order must be 2..100");
  if(!(f>>lead)||!isfinite(lead)||lead==0) throw runtime_error("Invalid leading coefficient");
  a.resize(n); b.assign(n,0);
  for(int j=n-1;j>=0;--j){if(!(f>>a[j])||!isfinite(a[j])) throw runtime_error("Invalid denominator"); a[j]/=lead;}
  // Относительная степень не менее двух исключает алгебраическую петлю в дифференциальной обратной связи.
  if(!(f>>m)||m<0||m>n-2) throw runtime_error("Numerator degree must be 0..n-2");
  for(int j=m;j>=0;--j){if(!(f>>b[j])||!isfinite(b[j])) throw runtime_error("Invalid numerator"); b[j]/=lead;}
 }
 double error(const vector<double>& x) const {double y=0; for(int j=0;j<n;++j)y+=b[j]*x[j]; return 1-y;}
 void rhs(const vector<double>& x,vector<double>& d,const PID& k) const {
  double e=error(x),dy=0; for(int j=0;j<n-1;++j)dy+=b[j]*x[j+1];
  double u=k[0]*e+k[1]*x[n]-k[2]*dy;
  for(int j=0;j<n-1;++j)d[j]=x[j+1];
  for(int j=0;j<n;++j)u-=a[j]*x[j];
  d[n-1]=u; d[n]=e;
 }
 // Интегрирование методом Рунге — Кутты 4-го порядка и вычисление IAE методом трапеций.
 double evaluate(const PID& k) const {
  vector<double> x(n+1,0),tmp(n+1),q1(n+1),q2(n+1),q3(n+1),q4(n+1);
  double cost=0,prev=1;
  for(int t=0;t<steps;++t){
   rhs(x,q1,k); for(int j=0;j<=n;++j)tmp[j]=x[j]+h*q1[j]/2;
   rhs(tmp,q2,k); for(int j=0;j<=n;++j)tmp[j]=x[j]+h*q2[j]/2;
   rhs(tmp,q3,k); for(int j=0;j<=n;++j)tmp[j]=x[j]+h*q3[j];
   rhs(tmp,q4,k); for(int j=0;j<=n;++j){x[j]+=h*(q1[j]+2*q2[j]+2*q3[j]+q4[j])/6; if(!isfinite(x[j])||abs(x[j])>1e12)return 1e100;}
   double e=abs(error(x)); cost+=h*(prev+e)/2; prev=e;
  } return isfinite(cost)?cost:1e100;
 }
};
int main(int argc,char** argv){try{
 if(argc!=6)throw runtime_error("Usage: pid_de plant.txt population generations steps seed");
 int np=stoi(argv[2]),G=stoi(argv[3]),N=stoi(argv[4]); unsigned seed=stoul(argv[5]);
 if(np<4||G<0||N<1)throw runtime_error("Invalid experiment parameters");
 Model model(argv[1],N); mt19937 rng(seed); uniform_real_distribution<double> real(0,1); uniform_int_distribution<int> idx(0,np-1),coord(0,2);
 vector<PID> pop(np),trial(np); vector<double> cost(np),tc(np); int threads=1;
 omp_set_dynamic(0);
 #pragma omp parallel
 { 
 #pragma omp single
 threads=omp_get_num_threads();
 }
 // Измеряем время оптимизации без учёта ввода и вывода.
 double start=omp_get_wtime();
 // Инициализация популяции и независимое вычисление целевой функции.
 for(auto& k:pop)for(double& v:k)v=20*real(rng);
 #pragma omp parallel for schedule(static)
 for(int i=0;i<np;++i)cost[i]=model.evaluate(pop[i]);
 for(int g=0;g<G;++g){
  // Все пробные векторы формируются из текущего поколения; случайные числа генерируются последовательно для воспроизводимости.
  for(int i=0;i<np;++i){int r1,r2,r3; do{r1=idx(rng);}while(r1==i); do{r2=idx(rng);}while(r2==i||r2==r1); do{r3=idx(rng);}while(r3==i||r3==r1||r3==r2); int forced=coord(rng);
   for(int j=0;j<3;++j){double v=clamp(pop[r1][j]+0.8*(pop[r2][j]-pop[r3][j]),0.0,20.0); trial[i][j]=(real(rng)<=0.9||j==forced)?v:pop[i][j];}}
  // Параллельная оценка пробных особей; после барьерной синхронизации выполняется отбор.
  #pragma omp parallel for schedule(static)
  for(int i=0;i<np;++i)tc[i]=model.evaluate(trial[i]);
  for(int i=0;i<np;++i)if(tc[i]<=cost[i]){pop[i]=trial[i];cost[i]=tc[i];}
 }
 int best=min_element(cost.begin(),cost.end())-cost.begin(); double elapsed=omp_get_wtime()-start;
 cout<<setprecision(17)<<model.n<<','<<np<<','<<G<<','<<N<<','<<seed<<','<<threads<<','<<elapsed<<','<<pop[best][0]<<','<<pop[best][1]<<','<<pop[best][2]<<','<<cost[best]<<'\n';
 return cost[best]>=1e100?2:0;
 }catch(const exception& e){cerr<<e.what()<<'\n';return 1;}}
