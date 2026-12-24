// Native constant-spin estimator. Sampling plans preserve NumPy choice() order.
// LAPACK dgesdd matches the reference SVD basis convention: arbitrary basis sign
// changes can move wrapped phases across branch cuts before directional unwrap.
// All plane fitting, unwrapping, phase RANSAC, regression and reference selection
// below execute natively; Python performs input/output packaging only.
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <numeric>
#include <tuple>
#include <cmath>
#include <stdexcept>
namespace py=pybind11;
using Eigen::MatrixXd; using Eigen::VectorXd; using Eigen::MatrixXi;
using Ids=std::vector<int>;
constexpr double pi=3.14159265358979323846;
static double median(std::vector<double> x){std::sort(x.begin(),x.end());int n=x.size();return n%2?x[n/2]:(x[n/2-1]+x[n/2])/2;}
static double quantile(std::vector<double> x,double p){std::sort(x.begin(),x.end());double k=p*(x.size()-1);int i=int(k);return x[i]+(k-i)*(x[std::min(i+1,int(x.size()-1))]-x[i]);}
static MatrixXd subset(const MatrixXd& x,const Ids& ids){MatrixXd a(ids.size(),x.cols());for(int i=0;i<int(ids.size());++i)a.row(i)=x.row(ids[i]);return a;}
static VectorXd take(const VectorXd& x,const Ids& ids){VectorXd a(ids.size());for(int i=0;i<int(ids.size());++i)a[i]=x[ids[i]];return a;}
static Ids select(const VectorXd& residual,double threshold){Ids ids;for(int i=0;i<residual.size();++i)if(residual[i]<=threshold)ids.push_back(i);return ids;}
static Ids compose(const Ids& a,const Ids& b){Ids c;for(int i:b)c.push_back(a[i]);return c;}
extern "C" void dgesdd_(const char*,const int*,const int*,double*,const int*,double*,double*,const int*,double*,const int*,double*,const int*,int*,int*);
struct Plane{MatrixXd b;VectorXd sv;};
static Plane plane(const MatrixXd& q){
 Eigen::Matrix4d g=q.transpose()*q,u,vt;Eigen::Vector4d sv;
 int n=4,lwork=1024,info=0,iwork[32];double work[1024];char job='A';
 dgesdd_(&job,&n,&n,g.data(),&n,sv.data(),u.data(),&n,vt.data(),&n,work,&lwork,iwork,&info);
 if(info)throw std::runtime_error("Quaternion-plane SVD failed");
 return {u.leftCols(2).transpose(),sv};
}
static VectorXd residual(const MatrixXd& q,const Plane& p){MatrixXd c=q*p.b.transpose();return (1-c.rowwise().norm().array()).max(0).matrix();}
static VectorXd phases(const MatrixXd& q,const Plane& p){MatrixXd c=q*p.b.transpose();VectorXd v(q.rows());for(int i=0;i<v.size();++i)v[i]=2*atan2(c(i,1),c(i,0));return v;}
struct Line{double intercept,slope,r2;VectorXd fitted;};
static Line line(const VectorXd& t,const VectorXd& y){VectorXd x=t.array()-t[0],dx=x.array()-x.mean(),dy=y.array()-y.mean();double slope=dx.dot(dy)/dx.squaredNorm(),intercept=y.mean()-slope*x.mean();VectorXd fit=(intercept+slope*x.array()).matrix();double total=dy.squaredNorm();return {intercept,slope,total<=1e-15?1:1-(y-fit).squaredNorm()/total,fit};}
static std::pair<VectorXd,double> unwrap_one(const VectorXd& t,VectorXd y,bool opposite){std::vector<double>d;for(int i=1;i<y.size();++i)d.push_back(y[i]-y[i-1]);double dir=median(d)>0?1:-1;if(opposite)dir=-dir;
 for(int i=1;i<y.size();++i){double delta=dir*(y[i]-y[i-1]);if(delta<0)y.tail(y.size()-i).array()+=dir*ceil(-delta/(2*pi))*2*pi;}
 std::vector<double> steps;for(int i=1;i<y.size();++i)steps.push_back((y[i]-y[i-1])/(t[i]-t[i-1]));double lo=quantile(steps,.25),hi=quantile(steps,.75),sum=0;int n=0;for(double v:steps)if(v>=lo&&v<=hi){sum+=v;++n;}double speed=sum/n,ratio=.5+exp(std::clamp(-dir*speed/300.,-40.,40.));
 for(int i=1;i<y.size();++i){double step=steps[i-1];if(dir*step<dir*(1-ratio)*speed)y.tail(y.size()-i).array()+=dir*2*pi;else if(dir*step>dir*(1+ratio)*speed)y.tail(y.size()-i).array()-=dir*2*pi;}
 return {y,line(t,y).r2};}
static VectorXd unwrap(const VectorXd&t,const VectorXd&y){auto a=unwrap_one(t,y,false);if(a.second<.95){auto b=unwrap_one(t,a.first,true);if(b.second>=a.second)return b.first;}return a.first;}
static Ids phase_ransac(const VectorXd&t,const VectorXd&y,const MatrixXi& samples,double threshold,int minimum){Ids best;double score=-INFINITY;for(int k=0;k<samples.rows();++k){int a=samples(k,0),b=samples(k,1);double dt=t[b]-t[a];if(std::abs(dt)<=1e-12)continue;double slope=(y[b]-y[a])/dt;VectorXd r=(y.array()-y[a]-slope*(t.array()-t[a])).abs().matrix();Ids ids=select(r,threshold);if(int(ids.size())<minimum)continue;auto fit=line(take(t,ids),take(y,ids));r=(y.array()-fit.intercept-fit.slope*(t.array()-t[ids[0]])).abs().matrix();ids=select(r,threshold);if(int(ids.size())<minimum)continue;double s=-take(r,ids).sum();if(ids.size()>best.size()||(ids.size()==best.size()&&s>score)){best=ids;score=s;}}return best;}
static Eigen::Quaterniond quat(const Eigen::RowVectorXd& v){return Eigen::Quaterniond(v[0],v[1],v[2],v[3]);}
static py::dict fit(const MatrixXd& packed,const VectorXd&t,const VectorXd&reproj,const VectorXd&matches,const MatrixXi& plane_samples,const std::vector<MatrixXi>& phase1,const std::vector<MatrixXi>& phase2,double plane_threshold,double phase_threshold,int minimum,double min_r2){
 py::dict out;out["valid"]=false;out["invalid_reason"]="Temporal fit failed";
 int n=t.size();if(n<minimum){out["invalid_reason"]="Too few valid poses";return out;}for(int i=1;i<n;++i)if(t[i]<=t[i-1]){out["invalid_reason"]="Valid-pose timestamps are not strictly increasing";return out;}
 MatrixXd q(n,4);std::vector<Eigen::Quaterniond> rotations;for(int i=0;i<n;++i){Eigen::Matrix3d r=packed.block<3,3>(3*i,0);Eigen::Quaterniond v(r);v.normalize();rotations.push_back(v);q.row(i)<<v.w(),v.x(),v.y(),v.z();if(i&&q.row(i-1).dot(q.row(i))<0)q.row(i)*=-1;}
 Plane p;Ids best;double score=-INFINITY;
 for(int k=0;k<plane_samples.rows();++k){Ids ids;for(int j=0;j<plane_samples.cols();++j)ids.push_back(plane_samples(k,j));Plane candidate=plane(subset(q,ids));bool ok=true;for(int j=0;j<2;++j){ids=select(residual(q,candidate),plane_threshold);if(int(ids.size())<minimum){ok=false;break;}candidate=plane(subset(q,ids));}if(!ok)continue;VectorXd r=residual(q,candidate);ids=select(r,plane_threshold);if(int(ids.size())<minimum)continue;double s=-take(r,ids).sum();if(ids.size()>best.size()||(ids.size()==best.size()&&s>score)){best=ids;p=candidate;score=s;}}
 if(best.empty()){out["invalid_reason"]="Quaternion-plane RANSAC did not find enough consistent poses";return out;}
 p=plane(subset(q,best));best=select(residual(q,p),plane_threshold);if(int(best.size())<minimum)return out;p=plane(subset(q,best));
 for(int pass=0;pass<2;++pass){VectorXd times=take(t,best),y=unwrap(times,take(phases(q,p),best));const auto& schedule=pass?phase2:phase1;Ids selected=phase_ransac(times,y,schedule.at(best.size()),phase_threshold,minimum);if(selected.empty()){out["invalid_reason"]="Phase-time RANSAC did not find enough consistent poses";return out;}best=compose(best,selected);p=plane(subset(q,best));}
 VectorXd times=take(t,best),wrapped=take(phases(q,p),best),unwrapped=unwrap(times,wrapped);auto fitline=line(times,unwrapped);
 Eigen::Quaterniond axisq=quat(p.b.row(1))*quat(p.b.row(0)).conjugate();Eigen::AngleAxisd axisangle(axisq);Eigen::Vector3d omega=axisangle.axis()*fitline.slope;
 using Score=std::tuple<double,double,double,long long,double>;
 auto reference=[&](const Eigen::Vector3d&w){Score winner;int ref=-1;double mid=median(std::vector<double>(times.data(),times.data()+times.size()));for(int ii=0;ii<int(best.size());++ii){int i=best[ii];std::vector<double>errs;for(int j:best){double dt=t[j]-t[i];Eigen::Quaterniond step=Eigen::Quaterniond::Identity();if(w.norm()>1e-15)step=Eigen::Quaterniond(Eigen::AngleAxisd(dt*w.norm(),w.normalized()));Eigen::Quaterniond delta=rotations[j]*(step*rotations[i]).conjugate();errs.push_back(2*atan2(delta.vec().norm(),std::abs(delta.w()))*180/pi);}double error=median(errs),rp=std::isfinite(reproj[i])?reproj[i]:180.;Score s={error+.15*rp,error,rp,std::llrint(-matches[i]*1000),std::abs(t[i]-mid)};if(ref<0||s<winner){winner=s;ref=ii;}}return std::make_pair(ref,winner);};
 auto plus=reference(omega),minus=reference(-omega);auto chosen=plus;if(std::get<0>(minus.second)<std::get<0>(plus.second)){omega=-omega;chosen=minus;}
 int ref=best[chosen.first];Eigen::Vector3d body=rotations[ref].conjugate()*omega;Eigen::VectorXi indices(best.size());for(int i=0;i<indices.size();++i)indices[i]=best[i];
 bool valid=fitline.r2>=min_r2;out["valid"]=valid;out["invalid_reason"]=valid?py::none():py::cast("Phase regression R^2 below threshold");
 out["inliers"]=indices;out["plane_residuals"]=residual(q,p);out["wrapped_phase_rad"]=wrapped;out["unwrapped_phase_rad"]=unwrapped;out["fitted_phase_rad"]=fitline.fitted;out["phase_residual_rad"]=VectorXd(unwrapped-fitline.fitted);out["rotation_plane_singular_values"]=p.sv;out["phase_slope_rad_s"]=fitline.slope;out["phase_intercept_rad"]=fitline.intercept;out["phase_r_squared"]=fitline.r2;out["angular_velocity_camera_rad_s"]=omega;out["angular_velocity_template_rad_s"]=body;out["reference_index"]=ref;out["reference_rotation_matrix"]=Eigen::Matrix3d(rotations[ref].toRotationMatrix());out["reference_trajectory_error_deg"]=std::get<1>(chosen.second);out["reference_reprojection_error_deg"]=std::get<2>(chosen.second);return out;
}
void bind_temporal(py::module_&m){m.def("temporal_fit",&fit);}
