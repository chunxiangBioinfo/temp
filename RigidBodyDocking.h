/*
===============================================================================
   Implementation of DE based rigid-body assembly in C/C++   

   This program is written by Chunxiang Peng at
   IOBIO-Lab
           
   Please report bugs and questions to pengcx@zjut.edu.cn
===============================================================================
*/
#ifndef RIGIDBODYDOCKING
#define RIGIDBODYDOCKING

#include <string.h>
#include <vector>
#include <queue>
#include<math.h>

#include "basic_fun.h"
#include "basic_fun_DEMO.h"
#include "random.h"
#include "CalculateEnergy.h"
#include "SADAEnergy.h"
#include "LBFGS_optimizer.h"
#include "Protein.h"
#include "OutputModel.h"
#include "GetDomRank.h"
#include "TMscore.h"
#include "FAPE.h"


using namespace std;

string bindir = getexepath();
double scale_factor = 5000;				// scale_factor of the energy score

///assemble a model using differential evolution method, return the pdb of the final model 
double **RigidBodyOptimize_DESubpopulation(
	string modeldir, 					// model path
	string modelname,					// model name
	double **solutions_input,
	double ** peakDistMap,
	double ** peakDistProbMap,
	double ** distMeanMap,
	double ** distVarianceMap,
	vector< vector<int> >AlnInd,		// align index of domain
	vector< vector<int> >domboundaryLoopRange,
	vector< vector<int> >FlenToDomNumRes,
	vector<double ***> dispro_dom,		// distance profile for each domain
	vector<int **> ifpro_dom,			// flag to check if there is distance profile
	int N_TEMP,							// number of templates for distance profile extracting
	int DPstep,							// step size of index for distance profile
	double templ_score_best,
	bool DiscontinuousproteinFlag,
	int populationSize,
	double *Xmax,
	double *Xmin,
	bool usingTpl,
	bool usingSADAEnergy,
	bool smallMove,
	bool flag_loopmodeling
);

///assemble a model using differential evolution method, return the pdb of the final model 
double **RigidBodyOptimize_DE_HybridSubpopulation(
	string modeldir, 					// model path
	vector<string> templateName,					// template models name
	double **solutions_input,
	double ** peakDistMap,
	double ** peakDistProbMap,
	double ** distMeanMap,
	double ** distVarianceMap,
	vector< vector<int> >AlnInd,		// align index of domain
	vector< vector<int> >domboundaryLoopRange,
	vector< vector<int> >FlenToDomNumRes,
	vector<double ***> dispro_dom,		// distance profile for each domain
	vector<int **> ifpro_dom,			// flag to check if there is distance profile
	int N_TEMP,							// number of templates for distance profile extracting
	int DPstep,							// step size of index for distance profile
	vector< double > templ_score,
	bool DiscontinuousproteinFlag,
	int populationSize,
	double *Xmax,
	double *Xmin,
	bool usingTpl,
	bool smallMove
);


double* RotationAndMoveToTerminal(
	vector<double **> xyz_dom,
	vector< vector<int> >AlnInd,
	vector<double *> rot_point,
	double *transf_para
	){
	int count = 0;
	int domNum = AlnInd.size();
	vector<double *> rigid_para;
	for( int d=0; d < xyz_dom.size(); d++ ){
		double *temp = new1DArr(6);
		for(int i = 0; i < 6; i++ ){
			temp[i] = transf_para[count];
			count ++;
		}
		temp[0] = 0.0;
		temp[1] = 0.0;
		temp[2] = 0.0;
		rigid_para.push_back( temp );
	}
	vector<double **> xyz_dom_temp;
//	xyz_dom_temp.push_back(xyz_dom[0]);
	xyz_dom_temp.push_back( Rotation_translation_euler_CA( xyz_dom[0], AlnInd[0].size(), rigid_para[0], rot_point[0] ) );
	for(int d = 1; d < xyz_dom.size(); d++){
		int len_dom = AlnInd[d].size();
//		double **xyz_dom_indivudual_temp = new2DArr( len_dom, 3 );
		double **xyz_dom_indivudual_temp = Rotation_translation_euler_CA( xyz_dom[d], len_dom, rigid_para[d], rot_point[d] );

		double xyz_lastdom_temp_Cterminal_CA[3];
//		double *target_point = new double[3];//new1DArr( 3 );
		int len_lastdom = AlnInd[d-1].size();
		xyz_lastdom_temp_Cterminal_CA[0] = xyz_dom_temp[d-1][len_lastdom-1][0];
		xyz_lastdom_temp_Cterminal_CA[1] = xyz_dom_temp[d-1][len_lastdom-1][1];
		xyz_lastdom_temp_Cterminal_CA[2] = xyz_dom_temp[d-1][len_lastdom-1][2];
		
		double *target_point = pointInSphere(xyz_lastdom_temp_Cterminal_CA);
		rigid_para[d][0] = target_point[0] - xyz_dom_indivudual_temp[0][0];
		rigid_para[d][1] = target_point[1] - xyz_dom_indivudual_temp[0][1];
		rigid_para[d][2] = target_point[2] - xyz_dom_indivudual_temp[0][2];
		
		xyz_dom_indivudual_temp = Rotation_translation_euler_CA( xyz_dom[d], len_dom, rigid_para[d], rot_point[d] );
		xyz_dom_temp.push_back(xyz_dom_indivudual_temp);
//		release1DArr<double>( target_point );
		delete []target_point;
		target_point = NULL;
	}
	for(int i = 0; i < rigid_para.size(); ++i){
		int index = 6 * i;
		transf_para[index + 0] = rigid_para[i][0];
		transf_para[index + 1] = rigid_para[i][1];
		transf_para[index + 2] = rigid_para[i][2];
	}
	
	for( int d=0; d<domNum; d++ ){
		release2DArr( AlnInd[d].size(), xyz_dom_temp[d] );
	}
	vector<double **>().swap( xyz_dom_temp );
	
	releaseVecT1D<double>( rigid_para );
	
	return transf_para;
}

double* RotationAndMoveToNonLoopTerminal(
	vector<double **> xyz_dom,
	vector< vector<int> >AlnInd,
	vector < vector <int> > domboundaryLoopRange,
	vector <vector<int> > FlenToDomNumRes,
	vector<double *> rot_point,
	double *transf_para
	){
	int count = 0;
	int domNum = AlnInd.size();
	vector<double *> rigid_para;
	for( int d=0; d < xyz_dom.size(); d++ ){
		double *temp = new1DArr(6);
		for(int i = 0; i < 6; i++ ){
			temp[i] = transf_para[count];
			count ++;
		}
		temp[0] = 0.0;
		temp[1] = 0.0;
		temp[2] = 0.0;
		rigid_para.push_back( temp );
	}
	vector<double **> xyz_dom_temp;
//	xyz_dom_temp.push_back(xyz_dom[0]);
	xyz_dom_temp.push_back( Rotation_translation_euler_CA( xyz_dom[0], AlnInd[0].size(), rigid_para[0], rot_point[0] ) );
	for(int d = 1; d < xyz_dom.size(); d++){
		int len_dom = AlnInd[d].size();
//		double **xyz_dom_indivudual_temp = new2DArr( len_dom, 3 );
		double **xyz_dom_indivudual_temp = Rotation_translation_euler_CA( xyz_dom[d], len_dom, rigid_para[d], rot_point[d] );

		double xyz_lastdom_temp_Cterminal_CA[3];
//		double *target_point = new double[3];//new1DArr( 3 );
		int res1, res2;
		res1 = FlenToDomNumRes[domboundaryLoopRange[d-1][0]][1];
		res2 = FlenToDomNumRes[domboundaryLoopRange[d-1][1]][1];

		xyz_lastdom_temp_Cterminal_CA[0] = xyz_dom_temp[d-1][res1][0];
		xyz_lastdom_temp_Cterminal_CA[1] = xyz_dom_temp[d-1][res1][1];
		xyz_lastdom_temp_Cterminal_CA[2] = xyz_dom_temp[d-1][res1][2];
		
		double r1 = 3.5;
		double r2 = (domboundaryLoopRange[d-1][1] - domboundaryLoopRange[d-1][0]) * 3.75;

		double *target_point = pointInHollowSphere(xyz_lastdom_temp_Cterminal_CA, r1, r2);
		rigid_para[d][0] = target_point[0] - xyz_dom_indivudual_temp[res2][0];
		rigid_para[d][1] = target_point[1] - xyz_dom_indivudual_temp[res2][1];
		rigid_para[d][2] = target_point[2] - xyz_dom_indivudual_temp[res2][2];
		
		xyz_dom_indivudual_temp = Rotation_translation_euler_CA( xyz_dom[d], len_dom, rigid_para[d], rot_point[d] );
		xyz_dom_temp.push_back(xyz_dom_indivudual_temp);
//		release1DArr<double>( target_point );
		delete []target_point;
		target_point = NULL;
	}
	for(int i = 0; i < rigid_para.size(); ++i){
		int index = 6 * i;
		transf_para[index + 0] = rigid_para[i][0];
		transf_para[index + 1] = rigid_para[i][1];
		transf_para[index + 2] = rigid_para[i][2];
	}
	
	for( int d=0; d<domNum; d++ ){
		release2DArr( AlnInd[d].size(), xyz_dom_temp[d] );
	}
	vector<double **>().swap( xyz_dom_temp );
	
	releaseVecT1D<double>( rigid_para );
	
	return transf_para;
}

///rotate to get all xyz according to the 6D vector of each domain
void getFinalxyz_6DVec(
	double *rigid_para_best,
	double ** xyzCA,
	double ** xyzCB,
	double ** xyz_all,
	Protein P,
	vector< vector<int> >AlnInd
){
	int num_dom = AlnInd.size();
	int numseq = P.size();
	int len_all = P.getAtomNum();
	
	//split the transform parameters into dom
	int count = 0;
	vector<double *> rigid_para;
	for( int d=0; d<num_dom; d++ ){
		double *temp = new1DArr(6);
		for(int j=0; j<6; j++ ){
			temp[j] = rigid_para_best[count];
			count ++;
		}
		rigid_para.push_back( temp );
	}
	
	// split CA atoms into dom
	vector<double **> xyz_dom;
	vector<double **> xyz_dom_CB;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double **temp = new2DArr( len_dom, 3 );
		double **temp_CB = new2DArr( len_dom, 3 );
		for( int i=0; i<len_dom; i++ ){
			int a = AlnInd[d][i] - 1;
			for( int j=0; j<3; j++ ){
				temp[i][j] = xyzCA[a][j];
				temp_CB[i][j] = xyzCB[a][j];
			}
		}
		xyz_dom.push_back( temp );
		xyz_dom_CB.push_back( temp_CB );
	}
	
	//get rotation point for each dom
	vector<double *> rot_point;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double *xyz_c = getCenterPoint( xyz_dom[d], len_dom );
		rot_point.push_back( xyz_c );
	}

	// transform to generate the final structure
	vector< double **> xyz_dom_final;
	vector< double **> xyz_dom_CB_final;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double **xyz_temp = Rotation_translation_euler_CA( xyz_dom[d], len_dom, rigid_para[d], rot_point[d] );
		double **xyz_temp_CB = Rotation_translation_euler_CA( xyz_dom_CB[d], len_dom, rigid_para[d], rot_point[d] );
		xyz_dom_final.push_back( xyz_temp );
		xyz_dom_CB_final.push_back( xyz_temp_CB );
	}
	
	// merge all xyzCA
	double **xyzCA_final = new2DArr( numseq, 3 );
	double **xyzCB_final = new2DArr( numseq, 3 );
	for( int r=0; r<numseq; r++ ){
		for( int d=0; d<num_dom; d++ ){
			for( int j=0; j<AlnInd[d].size(); j++ ){
				if ( r == AlnInd[d][j] - 1){
					for( int k=0; k<3; k++ ){
						xyzCA_final[r][k] = xyz_dom_final[d][j][k];
						xyzCB_final[r][k] = xyz_dom_CB_final[d][j][k];
					}
					break;
				}
			}
		}			
	}
	
	// get final xyz for all atom
	double **xyz_all_final = Rotate_allatom_dom( P, AlnInd, xyz_all, xyzCA, xyzCA_final );
	copy2DArr( xyz_all_final, xyz_all, 0, len_all-1, 3 );
	copy2DArr( xyzCA_final, xyzCA, 0, numseq-1, 3 );
	copy2DArr( xyzCB_final, xyzCB, 0, numseq-1, 3 );
	
	//free memory
	releaseVecT1D< double >( rigid_para );
	release2DArr( numseq, xyzCA_final );
	release2DArr( numseq, xyzCB_final );
	release2DArr( len_all, xyz_all_final );
	releaseVecT1D< double > ( rot_point );
	for( int d=0; d<num_dom; d++ ){
		release2DArr( AlnInd[d].size(), xyz_dom[d] );
		release2DArr( AlnInd[d].size(), xyz_dom_CB[d] );
		release2DArr( AlnInd[d].size(), xyz_dom_final[d] );
		release2DArr( AlnInd[d].size(), xyz_dom_CB_final[d] );
	}
	vector < double** >().swap( xyz_dom );
	vector < double** >().swap( xyz_dom_CB );
	vector < double** >().swap( xyz_dom_final );
	vector < double** >().swap( xyz_dom_CB_final );
}


/////////////////////////////////////////////////////////
/// Class of energy multifunc for 6D search
/////////////////////////////////////////////////////////
class RigidScoreMultifunc : public Multifunc {
public:
	RigidScoreMultifunc(
		int dim,
		vector<double **> xyz_dom,
		vector<double **> xyz_dom_CB,
		vector<double *> rot_point,
		RigidAssemblyEnergy_DEMO getEnergy,
		double scorescale,
		bool deriv_check
	) :
		_dim(dim),
		_xyz_dom( xyz_dom ),
		_xyz_dom_CB( xyz_dom_CB ),
		_rot_point ( rot_point ),
		_getEnergy ( getEnergy ),
		_scorescale_factor( scorescale ),
		_deriv_check( deriv_check )
	{
		B_EPS = 0.001;
	}

	~RigidScoreMultifunc() override = default;

	double operator ()( double *vars ) const override;

	void dfunc( double *vars, double *dE_dvars ) const override;

	void dump( double *x1, double *x2 ) const override;

private:
	int _dim;
	vector<double **> _xyz_dom;
	vector<double **> _xyz_dom_CB;
	vector<double *> _rot_point;
	RigidAssemblyEnergy_DEMO _getEnergy;
	double _scorescale_factor;
	bool _deriv_check;
	
	double B_EPS;
};


///  optimization multifunc
double RigidScoreMultifunc::operator ()( double *vars ) const {
	double score = 0.0;
	score = getEnergyInfo_DEMO( _getEnergy ).getTotalEnergy_6Dvec( _xyz_dom, _xyz_dom_CB, _rot_point, vars );
	return _scorescale_factor*score;
}


void RigidScoreMultifunc::dfunc(double *vars, double *gradient) const {		
	getEnergyInfo_DEMO( _getEnergy ).dE_d6Dvec( _xyz_dom, _xyz_dom_CB, _rot_point, vars, gradient );
}


void RigidScoreMultifunc::dump( double *x1, double *) const {
	// debug
	if ( _deriv_check ) {
		double *varsCopy = x1;

		double *dE_dvars;
		this->dfunc(x1, dE_dvars);

		double score = (*this)(x1);
		std::cerr << "[deriv] score = " << score << std::endl;
		for ( int i= 0; i<_dim; i++ ) {
			varsCopy[i] += B_EPS;
			double scorep = (*this)(varsCopy);
			varsCopy[i] -= 2*B_EPS;
			double scoren = (*this)(varsCopy);
			varsCopy[i] += B_EPS;
			std::cerr << "[deriv] x:" << i << "  B: " << x1[i] << "  A: " << dE_dvars[i] << "  N: "
				<< (scorep-scoren)/2*B_EPS << "    r: " << 2*B_EPS*dE_dvars[i]/(scorep-scoren) << std::endl;
		}
	}
}


class PointScoreComparator2{
public:
	bool operator()(std::pair< double, double * > Pair1, std::pair< double, double* > Pair2){
		return (Pair1.first < Pair2.first);
	}

};



/////////////////////////////////////////////////////////
/// Class of assemble model
/////////////////////////////////////////////////////////
class RigidAssembly{
public:
	RigidAssembly(
		int numseq,
		int num_dom,
		vector<double **> xyz_dom,
		vector<double **> xyz_dom_CB,
		vector<double *> rot_point,
		RigidAssemblyEnergy_DEMO getEnergy,
		int N_start
	) :	
		_numseq ( numseq ),
		_num_dom( num_dom ),
		_xyz_dom( xyz_dom ),
		_xyz_dom_CB( xyz_dom_CB ),
		_rot_point( rot_point ),
		_getEnergy ( getEnergy ),
		_N_start( N_start )
	{
		silent = true;
		dim = num_dom*6;
	}
	
	void get_inital_6DVec( );
	
	void run( vector< std::pair< double, double * > >& results, int N_top, double &score_best );
	
	// update the top results
	void update_results ( 
		vector< std::pair< double, double * > >& results, 
		double score,
		double *rigid_para
	) {
		double maxScore = results[0].first;
		int maxInd = 0;
		if ( results.size() > 1 ){
			for( int i = 1; i < results.size(); i++){
				if( results[i].first > maxScore ){
					maxScore = results[i].first;
					maxInd = i;
				}
			}
		}	
		if ( score <= maxScore && fabs( results[maxInd].first - score ) > 0.001 ){ 
			results[maxInd].first = score;
			for( int i=0; i<dim; i++ )
				results[maxInd].second[i] = rigid_para[i];
		}
	}

private:
	int _numseq;
	int _num_dom;
	vector<double **> _xyz_dom;
	vector<double **> _xyz_dom_CB;
	vector<double *> _rot_point;
	RigidAssemblyEnergy_DEMO _getEnergy;
	bool _fastdens;
	int _N_start;						// number of start points
	
	int dim;
	vector< double * > start_6D_vector;	// best inital 6D vector
	bool silent;
};


void RigidAssembly::get_inital_6DVec(){
	for( int i=0; i<_N_start; i++ ){
		int c = 0;
		double *temp = new1DArr( dim );
		if( i==0 ){
			for( int d=0; d<_num_dom; d++ ){
				temp[c+0] = 0;//RandomDouble1( -1, 1 );
				temp[c+1] = 0;//RandomDouble1( -1, 1 );
				temp[c+2] = 0;//RandomDouble1( -1, 1 );
				temp[c+3] = 0;//RandomDouble1( 0, 0.5 );
				temp[c+4] = 0;//RandomDouble1( 0, 0.5 );
				temp[c+5] = 0;//RandomDouble1( 0, 0.5 );
				c += 6;
			}
		}
		else{
			for( int d=0; d<_num_dom; d++ ){
				temp[c+0] = RandomDouble1( -2, 2 );
				temp[c+1] = RandomDouble1( -2, 2 );
				temp[c+2] = RandomDouble1( -2, 2 );
				temp[c+3] = RandomDouble1( 0, 1.0 );
				temp[c+4] = RandomDouble1( 0, 1.0 );
				temp[c+5] = RandomDouble1( 0, 1.0 );
				c += 6;
			}
		}
		start_6D_vector.push_back( temp );
	}	
}


/// run the grid search with LBFGS
void RigidAssembly::run( vector< std::pair< double, double * > >& results, int N_top, double &score_best ){	
	// initialize the results
	for(int i=0; i<N_top; i++){
		double *para = new1DArr(dim);
		std::pair < double, double * > temp = std::make_pair( 99999.0, para );
		results.push_back( temp );
	}
	
	// lbfgs
	RigidScoreMultifunc f_b( dim, _xyz_dom, _xyz_dom_CB, _rot_point, _getEnergy, scale_factor, false );
	Minimizer minimizer( f_b );
	
	// initially select the best start vectors
	get_inital_6DVec( );
	
	// grid search
	int iter_best = 0;	
	for(int iter = 0; iter < start_6D_vector.size(); iter ++ ){			
		double score = minimizer.run( start_6D_vector[iter], dim, 200, "fractional" );
		update_results ( results, score, start_6D_vector[iter] );
		if( iter == 0 ) score_best = score;
		
		//cout<<iter<<" "<<score<<endl;
		if ( score < score_best){
			if( fabs( score - score_best ) > 0.001 )	//avoid the same result
				iter_best = iter;
			score_best = score;
		}
		if( !silent )
			cout<<iter<<" "<<score/scale_factor<<endl;
	}
	//if( !silent )
		cout<<"The lowest energy "<< score_best/scale_factor <<" is detected in "<<iter_best<<"-th generation."<<endl;
	std::sort( results.begin(), results.end(), PointScoreComparator2() );	
}

///start from multiple models with atom positions, return the pdb of the final model 
void RigidBodyOptimize(
	string bindir,
	string distpath,					// predicted distance 
	string result_path, 				// model path
	string init_modelname,				// intial model name to get residue information
	string final_modelname,				// final model name
	vector< double ** > Fxyz_CA,		// CA atoms of all starting models
	vector< double ** > Fxyz_CB,		// CB atoms of all starting models
	vector< double ** > Fxyz_all,		// all atoms of all starting models
	vector< vector<int> > AlnInd,		// align index of domain
	double templ_score_best,			// the score of the best template
	int n_iter,							// number of iterations of LBFGS
	int N_top,							// number of top results for output
	vector<double ***> dispro_dom,		// distance profile for each domain
	vector<int **> ifpro_dom,			// flag to check if there is distance profile
	int N_TEMP,							// number of templates for distance profile extracting
	int DPstep,							// step size of index for distance profile
	int modelIndex
){	
	int num_dom = AlnInd.size();
	int N_start = 5;					// number of starting translation vector and euler angle for each initial model
	int N_mod = Fxyz_CA.size();			// number of initial model
	int dim = 6*num_dom;				// number of variables for optimization
	
	// read the initial information from pdb
	cout<<"read the initial information from pdb "<<endl;
	string modelpath = result_path + "/" + init_modelname;
	cout<<modelpath<<endl;
	Protein P(modelpath);
	int numseq = P.size();
	int len_all = P.getAtomNum();
	vector<string> restype = P.getResType();

	// read the distance information
	cout<<"read the distance information "<<endl;
	DeepPredRestraint_DP distRest( numseq, bindir, distpath, restype );
	bool flagcon = checkfile( distpath );
	if( flagcon ){
		distRest.readDistanceRes();
	}	
	
	// energy class
	double Rg_max = 0.0;
	double Rg_min = 2.849*pow( numseq, 0.319 );
	RigidAssemblyEnergy_DEMO getenergy( numseq, Rg_max, Rg_min, AlnInd, distRest, templ_score_best, 
		dispro_dom, ifpro_dom, N_TEMP, DPstep );

	//LBFGS optimization 
	double score_best = 9999999.0;	
	for (int iter=0; iter<n_iter; iter++ ){
		vector< double > all_score;
		vector< double* > all_rigid_para;
		for(int m=0; m<N_mod; m++ ){
			// split CA and CB atoms into dom
			vector<double **> xyz_dom;
			vector<double **> xyz_dom_CB;
			for( int d=0; d<num_dom; d++ ){
				int len_dom = AlnInd[d].size();
				double **temp = new2DArr( len_dom, 3 );
				double **temp_CB = new2DArr( len_dom, 3 );
				for( int i=0; i<len_dom; i++ ){
					int a = AlnInd[d][i] - 1;
					for( int j=0; j<3; j++ ){
						temp[i][j] = Fxyz_CA[m][a][j];
						temp_CB[i][j] = Fxyz_CB[m][a][j];
					}
				}
				xyz_dom.push_back( temp );
				xyz_dom_CB.push_back( temp_CB );
			}
		
			//get rotation point for each dom
			vector<double *> rot_point;
			for( int d=0; d<num_dom; d++ ){
				int len_dom = AlnInd[d].size();
				double *xyz_c = getCenterPoint( xyz_dom[d], len_dom );
				rot_point.push_back( xyz_c );
			}
		
			// LBFGS optimization
			double score = 0.0;
			RigidAssembly fit( numseq, num_dom, xyz_dom, xyz_dom_CB, rot_point, getenergy, N_start );
			vector< std::pair< double, double * > > results;
			fit.run( results, N_start, score );
			all_score.push_back( score );
			double *para_6D = new1DArr( dim );
			for( int i=0; i<dim; i++ ) 
				para_6D[i] = results[0].second[i];
			all_rigid_para.push_back( para_6D );
			
			// free memory
			for( int d=0; d<num_dom; d++ ){
				release2DArr( AlnInd[d].size(), xyz_dom[d] );
				release2DArr( AlnInd[d].size(), xyz_dom_CB[d] );
			}
			vector < double** >().swap( xyz_dom );
			vector < double** >().swap( xyz_dom_CB );						
			releaseVecT1D< double >( rot_point );
			for(int i=0; i< results.size(); i++)
				delete [] results[i].second;	
			vector< std::pair< double, double * > >().swap(results);		
		}

		//sort models and update xyz
		int *index = new1DIntArr( N_mod );
		for( int i=0; i<N_mod; i++ ) {
			index[i] = i;
		}
		index = quickSortAscendingInd ( all_score );
		
		vector<double **> all_xyzCA;
		vector<double **> all_xyzCB;
		vector<double **> all_xyzall;
		for( int i=0; i<N_mod; i++ ){
			int a = index[i];
			double ** xyzCA_temp = new2DArr( numseq, 3 );
			double ** xyzCB_temp = new2DArr( numseq, 3 );
			double ** xyzall_temp = new2DArr( len_all, 3 );
			copy2DArr( Fxyz_CA[a], xyzCA_temp, 0, numseq-1, 3 );
			copy2DArr( Fxyz_CB[a], xyzCB_temp, 0, numseq-1, 3 );
			copy2DArr( Fxyz_all[a], xyzall_temp, 0, len_all-1, 3 );
			getFinalxyz_6DVec( all_rigid_para[a], xyzCA_temp, xyzCB_temp, xyzall_temp, P, AlnInd );
			all_xyzCA.push_back( xyzCA_temp );
			all_xyzCB.push_back( xyzCB_temp );
			all_xyzall.push_back( xyzall_temp );
		}
		
		for( int i=0; i<N_mod; i++ ){
			copy2DArr( all_xyzCA[i], Fxyz_CA[i], 0, numseq-1, 3 );
			copy2DArr( all_xyzCB[i], Fxyz_CB[i], 0, numseq-1, 3 );
			copy2DArr( all_xyzall[i], Fxyz_all[i], 0, len_all-1, 3 );
		}
		
		score_best = all_score[index[0]];
		cout<<"Energy of the top "<<N_top<<" models:"<<endl;
		for( int i=0; i<N_top; i++ ){
			int a = index[i];		
			cout<<i<<" "<<all_score[a]/scale_factor<<endl;
		}
		
		delete [] index;
		release1DVec< double > ( all_score );
		releaseVecT1D< double >( all_rigid_para );
		for( int i=0; i<all_xyzCA.size(); i++ ){
			release2DArr( numseq, all_xyzCA[i] );
			release2DArr( numseq, all_xyzCB[i] );
			release2DArr( len_all, all_xyzall[i] );
		}
		vector < double** >().swap( all_xyzCA );
		vector < double** >().swap( all_xyzCB );
		vector < double** >().swap( all_xyzall );
	}
	cout<<"LBFGS optimization end"<<endl;
		
	//save the best model
	//SaveModel_6D( rigid_para_best, xyzCA_best, xyz_all_best, P, AlnInd, result_path, final_modelname, 0 );
	for( int m=0; m<N_top; m++ ){
		char save_model_name [1024];
		sprintf( save_model_name, "%s%d.pdb", final_modelname.substr( 0, final_modelname.length()-4 ).c_str(), modelIndex+1 ); 
		SaveModel( P, Fxyz_all[m], result_path, save_model_name );
	}

	// free memory
	vector<string> ().swap( restype );	
}

///Assemble a model using differential evolution method guided by homologues and analogues, return the pdb of the final model 
void RigidBodyOptimize_Multipopulation(
	string modeldir, 					// model path
	vector<string> templateName,					// model name
//	string nativepdbname,
	string predistPath,
//	vector< double * > solutions,
	vector< vector<int> > AlnInd,		// align index of domain
	vector<double ***> dispro_dom,		// distance profile for each domain
	vector<int **> ifpro_dom,			// flag to check if there is distance profile
	int N_TEMP,							// number of templates for distance profile extracting
	int DPstep,							// step size of index for distance profile
	vector< double > templ_score,
	bool DiscontinuousproteinFlag,
	bool flag_loopmodeling
){	
	cout<<"DE simulation ..."<<endl;
	int num_dom = AlnInd.size();
	double dens_radius = 5;
		
	// read the pdb
	string modelpath = modeldir + "/tempModel1.pdb";
	
//	string modelpath = modeldir + "/" + "pdb.pdb";

	cout<<"Loading initial model generated by LBFGS...."<<endl;
	Protein P(modelpath);
	int numseq = P.size();
	double **xyz_all = P.getAllAtomXYZs();
	int len_all = P.getAtomNum();
//	vector<string> restype = P.getResType();
	double **xyzCA = new2DArr(numseq, 3);
	double **xyzCB = new2DArr(numseq, 3);
//	double **xyzN = new2DArr(numseq, 3);
//	double **xyzC = new2DArr(numseq, 3);
	for(int i=0; i<numseq; i++){
		xyzCA[i] = P.getIthResidueCAXYZ(i);
		xyzCB[i] = P.getIthResidueCBXYZ(i);
//		xyzN[i] = P.getIthResidueNXYZ(i);
//		xyzC[i] = P.getIthResidueCXYZ(i);
	}
	
	cout<<"Loading template information...."<<endl;
	vector<double **> xyz_CA_templates;
	for( int i = 0; i < templateName.size(); ++i ){
		string template_modelpath = modeldir + "/" + templateName[i];
		cout<<template_modelpath<<endl;
		Protein P_template(template_modelpath);
		double **xyz_CA_template = new2DArr(numseq, 3);
		for(int i=0; i<numseq; i++){
			xyz_CA_template[i] = P_template.getIthResidueCAXYZ(i);
		}
		xyz_CA_templates.push_back(xyz_CA_template);
	}
	cout<<"Templates loading finish..."<<endl;
	
	// split CA atoms into domain (initial model)
	vector<double **>xyz_dom;
	vector<double **>xyz_dom_CB;
//	vector<double **>xyz_dom_N;
//	vector<double **>xyz_dom_C;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double **temp = new2DArr( len_dom, 3 );
		double **temp_CB = new2DArr( len_dom, 3 );
//		double **temp_N = new2DArr( len_dom, 3 );
//		double **temp_C = new2DArr( len_dom, 3 );
		
		for( int i=0; i<len_dom; i++ ){
			int a = AlnInd[d][i] - 1;
			for( int j=0; j<3; j++ ){
				temp[i][j] = xyzCA[a][j];
				temp_CB[i][j] = xyzCB[a][j];
//				temp_N[i][j] = xyzN[a][j];
//				temp_C[i][j] = xyzC[a][j];
			}
		}
		xyz_dom.push_back( temp );
		xyz_dom_CB.push_back( temp_CB );
//		xyz_dom_N.push_back( temp_N );
//		xyz_dom_C.push_back( temp_C );
		
	}
	
	// split CA atoms of templates into domain
	vector< vector<double **>> xyz_dom_templates;
	for( int i = 0; i < xyz_CA_templates.size(); ++i ){
		vector<double **>xyz_dom_template;
		for( int d = 0; d < num_dom; ++d ){
			int len_dom = AlnInd[d].size();
			double **temp_CA_template = new2DArr( len_dom, 3 );
			for( int j=0; j<len_dom; j++ ){
				int a = AlnInd[d][j] - 1;
				for(int m = 0; m < 3; ++m)
					temp_CA_template[j][m] = xyz_CA_templates[i][a][m];
			}
			xyz_dom_template.push_back( temp_CA_template );
		}
		xyz_dom_templates.push_back(xyz_dom_template);
	}
	
	//get rotation point for each domain
	vector<double *> rot_point;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double *xyz_c = getCenterPoint( xyz_dom[d], len_dom );
		rot_point.push_back( xyz_c );
	}
	
	double aveTplScore = 0.0;
	for(int i = 0; i < templ_score.size(); ++i){
		cout<<"template socre = "<<templ_score[i]<<endl;
		aveTplScore = aveTplScore + templ_score[i];
	}
	aveTplScore = aveTplScore / templ_score.size();
	
	// energy class
	double Rg_max = 0.0;
	double Rg_min = 2.849*pow( numseq, 0.319 );
	
	//DE optimization
	int dim = num_dom*6;
	int NP;//= solutions.size();
	double CR = 0.5, F = 0.5;
	int MAXGen = 100;
	double tolerance = 1.0e-8;
	int g_tol = 500*num_dom;
	int fe=0, G=0, g=0, a=0, b=0, c=0, d=0, e=0;
	double score = 0.0;
	double Edist = 0.0;
	double wfape = 5.0;
	double wdist = (1-aveTplScore);
	double RMSD = 0.0;
	int count = 0;
	
	double *Xmax = new1DArr( dim );
	double *Xmin = new1DArr( dim );
	
	for( int d=0; d<num_dom; d++ ){
		Xmin[count+0] = -dens_radius;//*(1-templ_score_best);
		Xmin[count+1] = -dens_radius;//*(1-templ_score_best);
		Xmin[count+2] = -dens_radius;//*(1-templ_score_best);
		Xmin[count+3] = 0;
		Xmin[count+4] = 0;
		Xmin[count+5] = 0;
		
		Xmax[count+0] = dens_radius;//*(1-templ_score_best);
		Xmax[count+1] = dens_radius;//*(1-templ_score_best);
		Xmax[count+2] = dens_radius;//*(1-templ_score_best);
		Xmax[count+3] = 2*M_PI;
		Xmax[count+4] = M_PI;
		Xmax[count+5] = 2*M_PI;
		count += 6;
	}
	
	cout<<"Load distance map ..."<<endl;
	bool flagdist = checkfile( predistPath );
	double ** peakDistMap = new2DArr( numseq, numseq );
	double ** peakDistProbMap = new2DArr( numseq, numseq );
	double ** distMeanMap = new2DArr( numseq, numseq );
	double ** distVarianceMap = new2DArr( numseq, numseq );
	
	if(flagdist){
		ifstream fin(predistPath.c_str());
		if(fin){
			string line;
			int res1, res2, bins;
			double distancePeak, probabilityPeak, mean, variance;
			double value, probability_1stbin;
			while(getline(fin, line)){
				istringstream words(line);
				words >> res1 >> res2 >> distancePeak >> probabilityPeak >> mean >> variance; //read native
				res1 = res1 - 1;
				res2 = res2 - 1;
				peakDistMap[res1][res2] = distancePeak;
				peakDistProbMap[res1][res2] = probabilityPeak;
				
				distMeanMap[res1][res2] = mean;
				distVarianceMap[res1][res2] = variance;
			}
		}
	}
	else{
		cout<<"distmap.txt can not find in. "<<predistPath<<endl;
		cout<<"Assembly domain models without using distance information. "<<predistPath<<endl;
//		exit(0);
	}
	
	int peakDistProbStatistic[10] = {0};
	for(int i = 0; i < xyz_dom_CB.size(); ++i){	
		for(int j = i+1; j < xyz_dom_CB.size(); ++j){
			for(int m = 0; m < AlnInd[i].size(); ++m){
				for(int n = 0; n < AlnInd[j].size(); ++n){
					int res1 = AlnInd[i][m] - 1;
					int res2 = AlnInd[j][n] - 1;
					if( peakDistProbMap[res1][res2] > 0.0 && peakDistProbMap[res1][res2] <= 0.1 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[0]++;
					}
					if( peakDistProbMap[res1][res2] > 0.1 && peakDistProbMap[res1][res2] <= 0.2 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[1]++;
					}
					if( peakDistProbMap[res1][res2] > 0.2 && peakDistProbMap[res1][res2] <= 0.3 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[2]++;
					}
					if( peakDistProbMap[res1][res2] > 0.3 && peakDistProbMap[res1][res2] <= 0.4 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[3]++;
					}
					if( peakDistProbMap[res1][res2] > 0.4 && peakDistProbMap[res1][res2] <= 0.5 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[4]++;
					}
					if( peakDistProbMap[res1][res2] > 0.5 && peakDistProbMap[res1][res2] <= 0.6 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[5]++;
					}
					if( peakDistProbMap[res1][res2] > 0.6 && peakDistProbMap[res1][res2] <= 0.7 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[6]++;
					}
					if( peakDistProbMap[res1][res2] > 0.7 && peakDistProbMap[res1][res2] <= 0.8 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[7]++;
					}
					if( peakDistProbMap[res1][res2] > 0.8 && peakDistProbMap[res1][res2] <= 0.9 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[8]++;
					}
					if( peakDistProbMap[res1][res2] > 0.9 && peakDistProbMap[res1][res2] <= 1.0 && fabs(res1 - res2) > 1 ){
						peakDistProbStatistic[9]++;
					}
				}
			}
		}
	}
	
	string peakDistProbStatisticPath = modeldir + "/peakDistProbStatistic.txt";	
	ofstream fout(peakDistProbStatisticPath.c_str());
	for( int i = 0; i < 10; ++i ){
		fout << peakDistProbStatistic[i]<<"	";
	}
	fout.close();
	
	int NP_subpopulation = 20;
	
	vector< double** > subPopulation;
	for( int n = 0; n < templateName.size(); ++n ){
		double ** Solution_subpopulation = new2DArr( NP_subpopulation, dim );
		for(int i=0; i<NP_subpopulation; i++){
			for(int j=0; j<dim; j++){
				if( i == 0 )
					Solution_subpopulation[i][j] = 0.0;
				else
					Solution_subpopulation[i][j] = RandomDouble( Xmin[j], Xmax[j] );
			}
		}
		subPopulation.push_back(Solution_subpopulation);
	}
	int NP_HybridSubpopulation = NP_subpopulation * templateName.size();
	double ** Solution_HybridSubpopulation = new2DArr( NP_HybridSubpopulation , dim ); //hybrid population
	for( int i = 0; i < NP_HybridSubpopulation; ++i){
		for(int j=0; j<dim; j++){
			if( i == 0 )
				Solution_HybridSubpopulation[i][j] = 0.0;
			else
				Solution_HybridSubpopulation[i][j] = RandomDouble( Xmin[j], Xmax[j] );
		}
	}
	
	
	cout<<"***********************************************************"<<endl;
	cout<<"*************                                    **********"<<endl;
	cout<<"*************     Domain assembly simulation     **********"<<endl;
	cout<<"*************                                    **********"<<endl;
	cout<<"***********************************************************"<<endl;
	
	cout<<"*************     Test information     **********"<<endl;
	cout<<"The first determination."<<endl;
	cout<<"Using Eclash and Ebd to determine whether accept new decoy by boltzman."<<endl;
	cout<<"The second determination."<<endl;
	cout<<"Using Eclash Ebd Etr and Edist(where the Edist is average distance error, cutoff of using distance is set to 0.3) to determine whether accept new decoy."<<endl;
	cout<<"For the hybrid subpopulation, if the average template scores is less than 0.80, we didn't use any template information in hybrid subpopulation."<<endl;
	
	bool usingTpl = false;
	bool smallMove = false;
	
	vector <vector<int> > domboundaryLoopRange;
	vector <string> secondaryStructure = getSS( bindir, modeldir, "tempModel1.pdb" );
	for(int i = 0; i < secondaryStructure.size(); ++i){
		cout<<secondaryStructure[i];
	}
	cout<<endl;
	
	changeSSforAssembly( secondaryStructure );
	for(int i = 0; i < secondaryStructure.size(); ++i){
		cout<<secondaryStructure[i];
	}
	cout<<endl;
	
	getboundaryLoopRange(AlnInd, domboundaryLoopRange, secondaryStructure, modeldir);
	cout<<"Test..."<<endl;
	
	vector <vector<int> > FlenToDomNumRes;
	getFlenToDomNumRes(AlnInd, FlenToDomNumRes);
	
	if(flag_loopmodeling && !DiscontinuousproteinFlag){
		cout<<"Loop modelling mode, mask some residue pairs in distance map..."<<endl;
		for(int range = 0; range < domboundaryLoopRange.size(); ++range){
			for(int i = domboundaryLoopRange[range][0]; i < domboundaryLoopRange[range][1]; ++i){
				for(int j = domboundaryLoopRange[range][0] + 1; j < domboundaryLoopRange[range][1]; ++j){
					peakDistMap[i][j] = 0;
					peakDistProbMap[i][j] = 0;
					
					distMeanMap[i][j] = 0;
					distVarianceMap[i][j] = 0;
				}
			}
		}
	}
	
	while( G < MAXGen ){
		cout<<"Generation "<< G <<endl;
		//According to generation, reset parameters.
		if( G == 0.05 * MAXGen ){
			cout <<"Add template information."<<endl;
			usingTpl = true;
		}
		
		if( G == 0.7 * MAXGen ){
			cout <<"***Small movement.***"<<endl;
			cout <<"Reset Xmin and Xmax."<<endl;
			
			smallMove = true;
			
			count = 0;
			for( int d=0; d<num_dom; d++ ){
				Xmin[count+0] = -(1-aveTplScore);
				Xmin[count+1] = -(1-aveTplScore);
				Xmin[count+2] = -(1-aveTplScore);
				Xmin[count+3] = 0.0;
				Xmin[count+4] = 0.0;
				Xmin[count+5] = 0.0;
				
				Xmax[count+0] = (1-aveTplScore);
				Xmax[count+1] = (1-aveTplScore);
				Xmax[count+2] = (1-aveTplScore);
				Xmax[count+3] = 0.5;
				Xmax[count+4] = 0.25;
				Xmax[count+5] = 0.5;
				count += 6;
			}
		}
		
		for( int n = 0; n < templateName.size(); ++n ){
			cout<<"Subpopulation "<< n <<" optimization "<<endl;
			bool usingSADAEnergy = false;
			
			double **solution_temp = RigidBodyOptimize_DESubpopulation(
																		modeldir, 
																		templateName[n], 
																		subPopulation[n], 
																		peakDistMap,
																		peakDistProbMap,
																		distMeanMap,
																		distVarianceMap,
																		AlnInd, 
																		domboundaryLoopRange, 
																		FlenToDomNumRes, 
																		dispro_dom, 
																		ifpro_dom, 
																		N_TEMP, 
																		DPstep, 
																		templ_score[n], 
																		DiscontinuousproteinFlag, 
																		NP_subpopulation, 
																		Xmax,
																		Xmin,
																		usingTpl,
																		usingSADAEnergy,
																		smallMove,
																		flag_loopmodeling
																		);
			for(int i = 0; i < NP_subpopulation; ++i){
				for(int j=0; j<dim; j++){
					subPopulation[n][i][j] = solution_temp[i][j];
				}
			}
			release2DArr( NP_subpopulation, solution_temp );
		}
		
//		int interval = NP_subpopulation/4;
//		for( int i = NP_HybridSubpopulation/2; i < NP_HybridSubpopulation; i = i + 10){
		for( int n = 0; n < subPopulation.size(); ++n ){
			int i = NP_HybridSubpopulation/2 + 10*n;
			for(int j=0; j<dim; j++){
				Solution_HybridSubpopulation[i+0][j] = subPopulation[n][0][j];
				Solution_HybridSubpopulation[i+1][j] = subPopulation[n][1][j];
				Solution_HybridSubpopulation[i+2][j] = subPopulation[n][2][j];
				Solution_HybridSubpopulation[i+3][j] = subPopulation[n][3][j];
				Solution_HybridSubpopulation[i+4][j] = subPopulation[n][4][j];
				Solution_HybridSubpopulation[i+5][j] = subPopulation[n][5][j];
				Solution_HybridSubpopulation[i+6][j] = subPopulation[n][6][j];
				Solution_HybridSubpopulation[i+7][j] = subPopulation[n][7][j];
				Solution_HybridSubpopulation[i+8][j] = subPopulation[n][8][j];
				Solution_HybridSubpopulation[i+9][j] = subPopulation[n][9][j];
			}
		}
			
//			for(int j=0; j<dim; j++){
//				Solution_HybridSubpopulation[i][j] = solution_temp[i][j];
//			}
//		}
		
		cout<<"Hybrid population optimization "<<endl;
		double **solution_temp = RigidBodyOptimize_DE_HybridSubpopulation(
																			modeldir, 
																			templateName, 
																			Solution_HybridSubpopulation, 
																			peakDistMap,
																			peakDistProbMap,
																			distMeanMap,
																			distVarianceMap,
																			AlnInd, 
																			domboundaryLoopRange, 
																			FlenToDomNumRes, 
																			dispro_dom, 
																			ifpro_dom, 
																			N_TEMP, 
																			DPstep, 
																			templ_score, 
																			DiscontinuousproteinFlag, 
																			NP_HybridSubpopulation, 
																			Xmax,
																			Xmin,
																			usingTpl,
																			smallMove
																			);
		for(int i = 0; i < NP_HybridSubpopulation; ++i){
			for(int j=0; j<dim; j++){
				Solution_HybridSubpopulation[i][j] = solution_temp[i][j];
			}
		}
		release2DArr( NP_HybridSubpopulation, solution_temp );
		
		if(G < MAXGen - 1){
			for(int n = 0; n < subPopulation.size(); ++n ){
				for(int j=0; j<dim; j++){
					subPopulation[n][10][j] = Solution_HybridSubpopulation[0][j];
					subPopulation[n][11][j] = Solution_HybridSubpopulation[1][j];
					subPopulation[n][12][j] = Solution_HybridSubpopulation[2][j];
					subPopulation[n][13][j] = Solution_HybridSubpopulation[3][j];
					subPopulation[n][14][j] = Solution_HybridSubpopulation[4][j];
					subPopulation[n][15][j] = Solution_HybridSubpopulation[5][j];
					subPopulation[n][16][j] = Solution_HybridSubpopulation[6][j];
					subPopulation[n][17][j] = Solution_HybridSubpopulation[7][j];
					subPopulation[n][18][j] = Solution_HybridSubpopulation[8][j];
					subPopulation[n][19][j] = Solution_HybridSubpopulation[9][j];
				}
			}
		}
		G++;
	}
	
	int modelNum = 0;
	cout<<"output homologue based models"<<endl;
	for( int i = 0; i < subPopulation.size() - 5; ++i ){
		double ** xyzCA_temp = new2DArr( numseq, 3 );
		double ** xyzCB_temp = new2DArr( numseq, 3 );
		double ** xyzall_temp = new2DArr( len_all, 3 );
		copy2DArr( xyzCA, xyzCA_temp, 0, numseq-1, 3 );
		copy2DArr( xyzCB, xyzCB_temp, 0, numseq-1, 3 );
		copy2DArr( xyz_all, xyzall_temp, 0, len_all-1, 3 );
		
		getFinalxyz_6DVec( subPopulation[i][0], xyzCA_temp, xyzCB_temp, xyzall_temp, P, AlnInd );

		char save_model_name [1024];
		//sprintf( save_model_name, "model%d.pdb", i+4 );
		sprintf( save_model_name, "model0%d.pdb", 1 + modelNum );
		cout<<save_model_name<<endl;
		
		SaveModel( P, xyzall_temp, modeldir, save_model_name );
		modelNum++;
		
		release2DArr( numseq, xyzCA_temp );
		release2DArr( numseq, xyzCB_temp );
		release2DArr( len_all, xyzall_temp );
	}
	
	cout<<"output analogue based models"<<endl;
	modelNum = 5;
	for( int i = subPopulation.size() - 5; i < subPopulation.size(); ++i ){
		double ** xyzCA_temp = new2DArr( numseq, 3 );
		double ** xyzCB_temp = new2DArr( numseq, 3 );
		double ** xyzall_temp = new2DArr( len_all, 3 );
		copy2DArr( xyzCA, xyzCA_temp, 0, numseq-1, 3 );
		copy2DArr( xyzCB, xyzCB_temp, 0, numseq-1, 3 );
		copy2DArr( xyz_all, xyzall_temp, 0, len_all-1, 3 );
		
		getFinalxyz_6DVec( subPopulation[i][0], xyzCA_temp, xyzCB_temp, xyzall_temp, P, AlnInd );

		char save_model_name [1024];
		//sprintf( save_model_name, "model%d.pdb", i+4 );
		if( modelNum != 9 ){
			sprintf( save_model_name, "model0%d.pdb", 1 + modelNum );
		}
		else{
			sprintf( save_model_name, "model%d.pdb", 1 + modelNum );
		}
		cout<<save_model_name<<endl;
		
		SaveModel( P, xyzall_temp, modeldir, save_model_name );
		modelNum++;
		
		release2DArr( numseq, xyzCA_temp );
		release2DArr( numseq, xyzCB_temp );
		release2DArr( len_all, xyzall_temp );
	}
	
	cout<<"output homologue and analogue hybrid models"<<endl;
	modelNum = 11;
	double ** diversitySolution = get3VecAccordingCosineSimilar(Solution_HybridSubpopulation, NP_HybridSubpopulation, dim);
	for(int i=0; i<2; i++){
		double ** xyzCA_temp = new2DArr( numseq, 3 );
		double ** xyzCB_temp = new2DArr( numseq, 3 );
		double ** xyzall_temp = new2DArr( len_all, 3 );
		copy2DArr( xyzCA, xyzCA_temp, 0, numseq-1, 3 );
		copy2DArr( xyzCB, xyzCB_temp, 0, numseq-1, 3 );
		copy2DArr( xyz_all, xyzall_temp, 0, len_all-1, 3 );
		
		getFinalxyz_6DVec( diversitySolution[i], xyzCA_temp, xyzCB_temp, xyzall_temp, P, AlnInd );

		char save_model_name [1024];
		sprintf( save_model_name, "model%d.pdb", 1 + modelNum );
		cout<<save_model_name<<endl;
		
		SaveModel( P, xyzall_temp, modeldir, save_model_name );
		modelNum++;
		
		release2DArr( numseq, xyzCA_temp );
		release2DArr( numseq, xyzCB_temp );
		release2DArr( len_all, xyzall_temp );
	}
	
	// free memory
	release2DArr( 3, diversitySolution );
	release2DArr( NP_HybridSubpopulation, Solution_HybridSubpopulation );
	for(int i = 0; i < templateName.size(); ++i){
		release2DArr( NP_subpopulation, subPopulation[i] );
	}
	vector<double **>().swap( subPopulation );
	
	release2VecT1D < int > ( FlenToDomNumRes );
	release2VecT1D < int > ( domboundaryLoopRange );
	vector<string>().swap(secondaryStructure);
	
	release2DArr( numseq, peakDistMap );
	release2DArr( numseq, peakDistProbMap );
	release2DArr( numseq, distMeanMap );
	release2DArr( numseq, distVarianceMap );
	
	delete [] Xmax;
	Xmax = NULL;
	delete [] Xmin;
	Xmin = NULL;
	
	releaseVecT1D< double > ( rot_point );
	
	for(int i = 0; i < templateName.size(); ++i ){
		for( int d=0; d<num_dom; d++ ){
			int len_dom = AlnInd[d].size();
			release2DArr( len_dom, xyz_dom_templates[i][d] );
		}
		vector<double **>().swap( xyz_dom_templates[i] );
	}
	vector< vector<double **>>().swap(xyz_dom_templates);
	
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		release2DArr( len_dom, xyz_dom[d] );
		release2DArr( len_dom, xyz_dom_CB[d] );
//		release2DArr( len_dom, xyz_dom_N[d] );
//		release2DArr( len_dom, xyz_dom_C[d] );
	}
	vector<double **>().swap( xyz_dom );
	vector<double **>().swap( xyz_dom_CB );
//	vector<double **>().swap( xyz_dom_N );
//	vector<double **>().swap( xyz_dom_C );
	
	for(int i = 0; i < templateName.size(); ++i){
		release2DArr( numseq, xyz_CA_templates[i] );
	}
	vector<double **>().swap( xyz_CA_templates );
	
	release2DArr( numseq, xyzCA );
	release2DArr( numseq, xyzCB );
//	release2DArr( numseq, xyzN );
//	release2DArr( numseq, xyzC );
	release2DArr( len_all, xyz_all );

//	vector<string>().swap( restype );
}

///assemble a model using differential evolution method, return the pdb of the final model 
double **RigidBodyOptimize_DESubpopulation(
	string modeldir, 					// model path
	string modelname,					// model name
	double **solutions_input,
	double ** peakDistMap,
	double ** peakDistProbMap,
	double ** distMeanMap,
	double ** distVarianceMap,
	vector< vector<int> >AlnInd,		// align index of domain
	vector< vector<int> >domboundaryLoopRange,
	vector< vector<int> >FlenToDomNumRes,
	vector<double ***> dispro_dom,		// distance profile for each domain
	vector<int **> ifpro_dom,			// flag to check if there is distance profile
	int N_TEMP,							// number of templates for distance profile extracting
	int DPstep,							// step size of index for distance profile
	double templ_score_best,
	bool DiscontinuousproteinFlag,
	int populationSize,
	double *Xmax,
	double *Xmin,
	bool usingTpl,
	bool usingSADAEnergy,
	bool smallMove,
	bool flag_loopmodeling
){	
//	cout<<"DE simulation ..."<<endl;
	int num_dom = AlnInd.size();
	double dens_radius = 5;
		
	// read the initial model
	string modelpath = modeldir + "/tempModel1.pdb";
	
//	cout<<"Loading initial model generated by LBFGS...."<<endl;
	Protein P(modelpath);
	int numseq = P.size();
	double **xyz_all = P.getAllAtomXYZs();
	int len_all = P.getAtomNum();
	vector<string> restype = P.getResType();
	double **xyzCA = new2DArr(numseq, 3);
	double **xyzCB = new2DArr(numseq, 3);
//	double **xyzN = new2DArr(numseq, 3);
//	double **xyzC = new2DArr(numseq, 3);
	for(int i=0; i<numseq; i++){
		xyzCA[i] = P.getIthResidueCAXYZ(i);
		xyzCB[i] = P.getIthResidueCBXYZ(i);
//		xyzN[i] = P.getIthResidueNXYZ(i);
//		xyzC[i] = P.getIthResidueCXYZ(i);
	}

//	cout<<"Loading template information...."<<endl;
	string template_modelpath = modeldir + "/" + modelname;
	Protein P_template(template_modelpath);
	double **xyz_CA_template = new2DArr(numseq, 3);
	for(int i=0; i<numseq; i++){
		xyz_CA_template[i] = P_template.getIthResidueCAXYZ(i);
	}
	
	// split CA atoms into dom
	vector<double **>xyz_dom;
	vector<double **>xyz_dom_template;
	vector<double **>xyz_dom_CB;
//	vector<double **>xyz_dom_N;
//	vector<double **>xyz_dom_C;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double **temp = new2DArr( len_dom, 3 );
		double **temp_CB = new2DArr( len_dom, 3 );
//		double **temp_N = new2DArr( len_dom, 3 );
//		double **temp_C = new2DArr( len_dom, 3 );
		
		double **temp_CA_template = new2DArr( len_dom, 3 );
		
		for( int i=0; i<len_dom; i++ ){
			int a = AlnInd[d][i] - 1;
			for( int j=0; j<3; j++ ){
				temp[i][j] = xyzCA[a][j];
				temp_CB[i][j] = xyzCB[a][j];
//				temp_N[i][j] = xyzN[a][j];
//				temp_C[i][j] = xyzC[a][j];
				
				temp_CA_template[i][j] = xyz_CA_template[a][j];
				
//				temp[i][j] = xyz_NA_CA[a][j];
//				temp_CB[i][j] = xyz_NA_CB[a][j];
			}
		}
		xyz_dom.push_back( temp );
		xyz_dom_CB.push_back( temp_CB );
//		xyz_dom_N.push_back( temp_N );
//		xyz_dom_C.push_back( temp_C );
		
		xyz_dom_template.push_back( temp_CA_template );
	}
	//get rotation point for each dom
	vector<double *> rot_point;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double *xyz_c = getCenterPoint( xyz_dom[d], len_dom );
		rot_point.push_back( xyz_c );
	}
	
	// energy class
	double Rg_max = 0.0;
	double Rg_min = 2.849*pow( numseq, 0.319 );
	DeepPredRestraint_DP distRest( numseq, bindir, "none", restype );
	RigidAssemblyEnergy_SADA getEnergy( numseq, Rg_max, Rg_min, AlnInd, distRest, templ_score_best, dispro_dom, ifpro_dom, N_TEMP, DPstep );

	//DE optimization
	int dim = num_dom*6;
	int NP = populationSize;
	double CR = 0.5, F = 0.5;
	int MAXGen = 100;
	double tolerance = 1.0e-8;
	int g_tol = 500*num_dom;
	int fe=0, G=0, g=0, a=0, b=0, c=0, d=0, e=0;
	double score = 9999;
	double Etpl = 9999;
	double Edist = 9999;
	double wfape = 10.0;
	double wdist = (1-templ_score_best);
	double RMSD = 0.0;
//	double *Xmax = new1DArr( dim );
//	double *Xmin = new1DArr( dim );
//	int count = 0;

	//weight setting
	if(templ_score_best >= 0.70 && templ_score_best < 0.80 ){
		wfape = wfape * 0.5;
	}
	else if(templ_score_best >= 0.80 && templ_score_best <=0.90){
		wfape = wfape * 0.1;
	}
	else if( templ_score_best > 0.90 ){
		wfape = wfape * 0.05;
	}
	
	double **transVec_1 = new2DArr( NP, dim );
	double **transVec_2 = new2DArr( NP, dim );
	
	double **finalSolutions = new2DArr( NP, dim );
	
	double *Fadapt = new1DArr( NP );
	double *CRadapt = new1DArr( NP );
	double *target = new1DArr( dim );
	double *trial = new1DArr( dim );
	
	double *cost_commonE = new1DArr ( NP );
	double *costtemp_commonE = new1DArr ( NP );
	double *cost_Etpl = new1DArr ( NP );
	double *costtemp_Etpl = new1DArr ( NP );
	
	
//	cout<<"***********************************************************"<<endl;
//	cout<<"*************                                    **********"<<endl;
//	cout<<"*************     Domain assembly simulation     **********"<<endl;
//	cout<<"*************                                    **********"<<endl;
//	cout<<"***********************************************************"<<endl;
	//initialization
	for(int i=0; i<NP; i++){
		Fadapt[i] = RandomDouble( 0.1, 0.9 );
		CRadapt[i] = RandomDouble( 0, 1 );
		for(int j=0; j<dim; j++){
			transVec_1[i][j] = solutions_input[i][j];
			target[j] = transVec_1[i][j];
		}
		
		cost_commonE[i] = getEnergy.getCommonEnergy_6Dvec( xyz_dom, xyz_dom_CB, rot_point, target, true );



		if(usingSADAEnergy){
			cost_Etpl[i] = getEnergy.getTotalEnergy_6Dvec_sada( xyz_dom, xyz_dom_CB, rot_point, target, xyz_dom_template, true )
							+ wdist*getEnergy.getDistEnergy_6Dvec_sada(xyz_dom_CB, rot_point, distMeanMap, distVarianceMap, target);
		}
		else{
			cost_Etpl[i] = getEnergy.getTotalEnergy_6Dvec( xyz_dom, xyz_dom_CB, rot_point, target, xyz_dom_template, true )
							+ wfape*getEnergy.getDistEnergy_6Dvec(xyz_dom_CB, rot_point, peakDistMap, peakDistProbMap, target);
		}

		fe++;
	}

	double Emin_common = minimum( cost_commonE, NP );
	int best_common = Best( cost_commonE, NP );
	
	double Emin_Etpl = minimum( cost_Etpl, NP );
	int best_Etpl = Best( cost_Etpl, NP );
	
	double opti = Emin_Etpl;

	while( G < MAXGen ){
		for(int i=0; i<NP; i++){
			do a = RandomInt( 0, NP-1 ); while ( a==i );
			do b = RandomInt( 0, NP-1 ); while ( b==i || b==a );
			do c = RandomInt( 0, NP-1 ); while ( c==i || c==a || c==b );	
			F = normrnd(0.5, 0.3);
			if(RandomDouble(0, 1) < 0.1){
				Fadapt[i] = 0.1 + 0.9*RandomDouble(0, 1);
			}
			if(RandomDouble(0, 1) < 0.1){
				CRadapt[i] = RandomDouble(0, 1);
			}
			int j = RandomInt( 0, dim-1 );

			//mutation
			if( !smallMove ){
				//(large movement)
				for(int k=0; k<dim; k++){
					trial[k] = transVec_1[c][k] + Fadapt[i]*( transVec_1[a][k] - transVec_1[b][k] );
					if( trial[k] > Xmax[k] || trial[k] < Xmin[k] )
						trial[k] = RandomDouble1( Xmin[k], Xmax[k] );
				}
			}
			else{
				//(small movement)
				double *detaltrial = new1DArr( dim );
				for(int k=0; k<dim; k++){
					detaltrial[k] = F*( transVec_1[a][k] - transVec_1[b][k] );
					if( detaltrial[k] > Xmax[k] || detaltrial[k] < Xmin[k] )
						detaltrial[k] = RandomDouble1( Xmin[k], Xmax[k] );
					trial[k] = transVec_1[i][k] + detaltrial[k];
				}
				delete [] detaltrial;
				detaltrial = NULL;
			}

			//crossover
			for(int k=0; k<dim; k++){
				if(RandomDouble1(0,1) < CRadapt[i] || k==j){
					
				}
				else
					trial[k] = transVec_1[i][k];
			}
			
			if( !smallMove ){
				trial[0] = 0.0; trial[1] = 0.0; trial[2] = 0.0; trial[3] = 0.0; trial[4] = 0.0; trial[5] = 0.0;
			}
			if(!DiscontinuousproteinFlag){
//				cout<<"continue domains"<<endl;
				if( !smallMove ){
					if(!flag_loopmodeling)
						trial = RotationAndMoveToTerminal(xyz_dom, AlnInd, rot_point, trial);
					else
						trial = RotationAndMoveToNonLoopTerminal( xyz_dom, AlnInd, domboundaryLoopRange, FlenToDomNumRes, rot_point, trial);
				}
			}

			score = getEnergy.getCommonEnergy_6Dvec( xyz_dom, xyz_dom_CB, rot_point, trial, true );
		
			fe ++;
			
			if( usingSADAEnergy || BoltzmanDetermination(cost_commonE[i], score, 0.5) || score < 0.25*num_dom ){
//			if( score < cost_commonE[i] || score < 0.5*num_dom ){
				if(usingSADAEnergy){
					Etpl = getEnergy.getTotalEnergy_6Dvec_sada( xyz_dom, xyz_dom_CB, rot_point, trial, xyz_dom_template, true )
							+ wdist*getEnergy.getDistEnergy_6Dvec_sada(xyz_dom_CB, rot_point, distMeanMap, distVarianceMap, trial);
				}
				else{
					Etpl = getEnergy.getTotalEnergy_6Dvec( xyz_dom, xyz_dom_CB, rot_point, trial, xyz_dom_template, true )
							+ wfape*getEnergy.getDistEnergy_6Dvec(xyz_dom_CB, rot_point, peakDistMap, peakDistProbMap, trial);
				}
						
				if( !usingTpl || Etpl < cost_Etpl[i] ){	//
					for( int j=0; j<dim; j++ )
						transVec_2[i][j] = trial[j];
					
					costtemp_commonE[i] = score;
					costtemp_Etpl[i] = Etpl;
//					cout<<"Accept! Etpl = "<<Etpl<<endl;
				}
				else{
					for( int j=0; j<dim; j++ )
						transVec_2[i][j] = transVec_1[i][j];
					costtemp_commonE[i] = cost_commonE[i];
					costtemp_Etpl[i] = cost_Etpl[i];
				}
			}
			else{
				for( int j=0; j<dim; j++ )
					transVec_2[i][j] = transVec_1[i][j];
				costtemp_commonE[i] = cost_commonE[i];
				costtemp_Etpl[i] = cost_Etpl[i];
			}
		}
		
		for( int i=0; i<NP; i++ ){
			for( int j=0; j<dim; j++ )
				transVec_1[i][j] = transVec_2[i][j];
			cost_commonE[i] = costtemp_commonE[i];
			cost_Etpl[i] = costtemp_Etpl[i];
		}
		
		opti = minimum( cost_Etpl, NP );
		
		if( fabs(opti - Emin_Etpl ) < tolerance ) g++;
		else g = 0;
		
		if ( opti < Emin_Etpl ){
			Emin_Etpl = opti;
			best_Etpl = Best(cost_Etpl, NP);
		}
		G++;
	}
	
	double *cost_EtplForRank = new1DArr ( NP );
	for( int i = 0; i < NP; ++i){
		cost_EtplForRank[i] = cost_Etpl[i];
	}
	
	int *ind = quickSortAscendingInd( cost_EtplForRank, NP );
	for(int i=0; i<NP; i++){
		int a = ind[i];
		
		for(int j=0; j<dim; j++){
			finalSolutions[i][j] = transVec_1[a][j];
		}
		
		if( i == 0 ){
			cout<<"Etot = "<<cost_Etpl[a]<<", Ecommon = "<<cost_commonE[a]<<endl;
		}
	}
	
	// free memory
	delete [] ind;
	ind = NULL;
	delete [] cost_EtplForRank;
	cost_EtplForRank = NULL;
	delete [] cost_commonE;
	cost_commonE = NULL;
	delete [] costtemp_commonE;
	costtemp_commonE = NULL;
	delete [] cost_Etpl;
	cost_Etpl = NULL;
	delete [] costtemp_Etpl;
	costtemp_Etpl = NULL;
	delete [] CRadapt;
	CRadapt = NULL;
	delete [] Fadapt;
	Fadapt = NULL;
	delete [] target;
	target = NULL;
	delete [] trial;
	trial = NULL;
	release2DArr( NP, transVec_1 );
	release2DArr( NP, transVec_2 );
	
//	delete [] Xmax;
//	Xmax = NULL;
//	delete [] Xmin;
//	Xmin = NULL;
	
//	release2DArr( numseq, xyzN );
//	release2DArr( numseq, xyzC );
	releaseVecT1D< double > ( rot_point );
	release2DArr( numseq, xyz_CA_template );
	release2DArr( len_all, xyz_all );
	
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		release2DArr( len_dom, xyz_dom[d] );
		release2DArr( len_dom, xyz_dom_template[d] );
		release2DArr( len_dom, xyz_dom_CB[d] );
//		release2DArr( len_dom, xyz_dom_N[d] );
//		release2DArr( len_dom, xyz_dom_C[d] );
	}
	vector<double **>().swap( xyz_dom );
	vector<double **>().swap( xyz_dom_template );
	vector<double **>().swap( xyz_dom_CB );
//	vector<double **>().swap( xyz_dom_N );
//	vector<double **>().swap( xyz_dom_C );
	
	release2DArr( numseq, xyzCA );
	release2DArr( numseq, xyzCB );
	vector<string>().swap( restype );
	
	return finalSolutions;
}

///assemble a model using differential evolution method, return the pdb of the final model 
double **RigidBodyOptimize_DE_HybridSubpopulation(
	string modeldir, 					// model path
	vector<string> templateName,					// template models name
	double **solutions_input,
	double ** peakDistMap,
	double ** peakDistProbMap,
	double ** distMeanMap,
	double ** distVarianceMap,
	vector< vector<int> >AlnInd,		// align index of domain
	vector< vector<int> >domboundaryLoopRange,
	vector< vector<int> >FlenToDomNumRes,
	vector<double ***> dispro_dom,		// distance profile for each domain
	vector<int **> ifpro_dom,			// flag to check if there is distance profile
	int N_TEMP,							// number of templates for distance profile extracting
	int DPstep,							// step size of index for distance profile
	vector< double > templ_score,
	bool DiscontinuousproteinFlag,
	int populationSize,
	double *Xmax,
	double *Xmin,
	bool usingTpl,
	bool smallMove
){	
//	cout<<"DE simulation ..."<<endl;
	int num_dom = AlnInd.size();
	double dens_radius = 5;
		
	// read the initial model
	string modelpath = modeldir + "/tempModel1.pdb";
	
//	cout<<"Loading initial model generated by LBFGS...."<<endl;
	Protein P(modelpath);
	int numseq = P.size();
	double **xyz_all = P.getAllAtomXYZs();
	int len_all = P.getAtomNum();
	vector<string> restype = P.getResType();
	double **xyzCA = new2DArr(numseq, 3);
	double **xyzCB = new2DArr(numseq, 3);
	for(int i=0; i<numseq; i++){
		xyzCA[i] = P.getIthResidueCAXYZ(i);
		xyzCB[i] = P.getIthResidueCBXYZ(i);
	}

//	cout<<"Loading template information...."<<endl;
	vector<double **> xyz_CA_templates;
	for( int i = 0; i < templateName.size(); ++i ){
		string template_modelpath = modeldir + "/" + templateName[i];
//		cout<<template_modelpath<<endl;
		Protein P_template(template_modelpath);
		double **xyz_CA_template = new2DArr(numseq, 3);
		for(int i=0; i<numseq; i++){
			xyz_CA_template[i] = P_template.getIthResidueCAXYZ(i);
		}
		xyz_CA_templates.push_back(xyz_CA_template);
	}
//	cout<<"Templates loading finish..."<<endl;
	
//	split CA atoms into dom
	vector<double **>xyz_dom;
	vector<double **>xyz_dom_CB;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double **temp = new2DArr( len_dom, 3 );
		double **temp_CB = new2DArr( len_dom, 3 );
		
		double **temp_CA_template = new2DArr( len_dom, 3 );
		
		for( int i=0; i<len_dom; i++ ){
			int a = AlnInd[d][i] - 1;
			for( int j=0; j<3; j++ ){
				temp[i][j] = xyzCA[a][j];
				temp_CB[i][j] = xyzCB[a][j];
			}
		}
		xyz_dom.push_back( temp );
		xyz_dom_CB.push_back( temp_CB );
	}
	
	vector< vector<double **>> xyz_dom_templates;
	for( int i = 0; i < xyz_CA_templates.size(); ++i ){
		vector<double **>xyz_dom_template;
		for( int d = 0; d < num_dom; ++d ){
			int len_dom = AlnInd[d].size();
			double **temp_CA_template = new2DArr( len_dom, 3 );
			for( int j=0; j<len_dom; j++ ){
				int a = AlnInd[d][j] - 1;
				for(int m = 0; m < 3; ++m)
					temp_CA_template[j][m] = xyz_CA_templates[i][a][m];
			}
			xyz_dom_template.push_back( temp_CA_template );
		}
		xyz_dom_templates.push_back(xyz_dom_template);
	}
	
	//get rotation point for each dom
	vector<double *> rot_point;
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		double *xyz_c = getCenterPoint( xyz_dom[d], len_dom );
		rot_point.push_back( xyz_c );
	}
	
	// energy class
	double Rg_max = 0.0;
	double Rg_min = 2.849*pow( numseq, 0.319 );
	DeepPredRestraint_DP distRest( numseq, bindir, "none", restype );
	
	double aveTplScore = 0.0;
	for(int i = 0; i < templ_score.size(); ++i){
//		cout<<"template socre = "<<templ_score[i]<<endl;
		aveTplScore = aveTplScore + templ_score[i];
	}
	aveTplScore = aveTplScore / templ_score.size();
	RigidAssemblyEnergy_SADA getEnergy( numseq, Rg_max, Rg_min, AlnInd, distRest, aveTplScore, dispro_dom, ifpro_dom, N_TEMP, DPstep );

	//DE optimization
	int dim = num_dom*6;
	int NP = populationSize;
	double CR = 0.5, F = 0.5;
	int MAXGen = 100;
	double tolerance = 1.0e-8;
	int g_tol = 500*num_dom;
	int fe=0, G=0, g=0, a=0, b=0, c=0, d=0, e=0;
	double score = 9999;
	double Etpl = 9999;
	double Edist = 9999;
	double wfape = 10.0;
	double wdist = (1-aveTplScore);
	double RMSD = 0.0;
	
	//weight setting
	if(aveTplScore >= 0.70 && aveTplScore < 0.80 ){
		wfape = wfape * 0.5;
	}
	else if(aveTplScore >= 0.80 && aveTplScore <=0.90){
		wfape = wfape * 0.1;
	}
	else if( aveTplScore > 0.90 ){
		wfape = wfape * 0.05;
	}
	
	double **transVec_1 = new2DArr( NP, dim );
	double **transVec_2 = new2DArr( NP, dim );
	
	double **finalSolutions = new2DArr( NP, dim );
	
	double *Fadapt = new1DArr( NP );
	double *CRadapt = new1DArr( NP );
	double *target = new1DArr( dim );
	double *trial = new1DArr( dim );
	
	double *cost_commonE = new1DArr ( NP );
	double *costtemp_commonE = new1DArr ( NP );
	double *cost_Etpl = new1DArr ( NP );
	double *costtemp_Etpl = new1DArr ( NP );
	
	
//	cout<<"***********************************************************"<<endl;
//	cout<<"*************                                    **********"<<endl;
//	cout<<"*************   Domain assembly simulation(HB)   **********"<<endl;
//	cout<<"*************                                    **********"<<endl;
//	cout<<"***********************************************************"<<endl;
	//initialization
	for(int i=0; i<NP; i++){
		Fadapt[i] = RandomDouble( 0.1, 0.9 );
		CRadapt[i] = RandomDouble( 0, 1 );
		for(int j=0; j<dim; j++){
			transVec_1[i][j] = solutions_input[i][j];
			target[j] = transVec_1[i][j];
		}
		
//		Edist = wfape*getEnergy.getDistEnergy_6Dvec(xyz_dom_CB, rot_point, peakDistMap, peakDistProbMap, target);
		Edist = wdist*getEnergy.getDistEnergy_6Dvec_sada(xyz_dom_CB, rot_point, distMeanMap, distVarianceMap, target);
//		cost_commonE[i] = getEnergy.getTotalEnergy_AllTpls_6Dvec( xyz_dom, xyz_dom_CB, rot_point, target, xyz_dom_templates, templ_score, aveTplScore, true ) + wfape*Edist;
		cost_commonE[i] = getEnergy.getCommonEnergy_6Dvec( xyz_dom, xyz_dom_CB, rot_point, target, true );
//		cost_Etpl[i] = getEnergy.getAllTplEnergy_6Dvec( xyz_dom, rot_point, target, xyz_dom_templates, templ_score, true );
//		cost_Etpl[i] = getEnergy.getTotalEnergy_AllTpls_6Dvec( xyz_dom, xyz_dom_CB, rot_point, target, xyz_dom_templates, templ_score, true );
		cost_Etpl[i] = getEnergy.getTotalEnergy_AllTpls_6Dvec( xyz_dom, xyz_dom_CB, rot_point, target, xyz_dom_templates, templ_score, aveTplScore, true ) + Edist;
//		cost_Etpl[i] = cost_commonE[i];	//without template
		fe++;
	}

	double Emin_common = minimum( cost_commonE, NP );	
	int best_common = Best( cost_commonE, NP );
	
	double Emin_Etpl = minimum( cost_Etpl, NP );
	int best_Etpl = Best( cost_Etpl, NP );
	
	double opti = Emin_Etpl;

	while( G < MAXGen ){
		for(int i=0; i<NP; i++){
			do a = RandomInt( 0, NP-1 ); while ( a==i );
			do b = RandomInt( 0, NP-1 ); while ( b==i || b==a );
			do c = RandomInt( 0, NP-1 ); while ( c==i || c==a || c==b );	
			F = normrnd(0.5, 0.3);
			if(RandomDouble(0, 1) < 0.1){
				Fadapt[i] = 0.1 + 0.9*RandomDouble(0, 1);
			}
			if(RandomDouble(0, 1) < 0.1){
				CRadapt[i] = RandomDouble(0, 1);
			}
			int j = RandomInt( 0, dim-1 );

			if( !smallMove ){
				//mutation (large movement)
				for(int k=0; k<dim; k++){
					trial[k] = transVec_1[c][k] + Fadapt[i]*( transVec_1[a][k] - transVec_1[b][k] );
					if( trial[k] > Xmax[k] || trial[k] < Xmin[k] )
						trial[k] = RandomDouble1( Xmin[k], Xmax[k] );
				}
			}
			else{
				//mutation (small movement)
				double *detaltrial = new1DArr( dim );
				for(int k=0; k<dim; k++){
					detaltrial[k] = F*( transVec_1[a][k] - transVec_1[b][k] );
					if( detaltrial[k] > Xmax[k] || detaltrial[k] < Xmin[k] )
						detaltrial[k] = RandomDouble1( Xmin[k], Xmax[k] );
					trial[k] = transVec_1[i][k] + detaltrial[k];
				}
				delete [] detaltrial;
				detaltrial = NULL;
			}
			
			//crossover
			for(int k=0; k<dim; k++){
				if(RandomDouble1(0,1) < CRadapt[i] || k==j){
					
				}
				else
					trial[k] = transVec_1[i][k];
			}
			trial[0] = 0.0; trial[1] = 0.0; trial[2] = 0.0; trial[3] = 0.0; trial[4] = 0.0; trial[5] = 0.0;
			if(!DiscontinuousproteinFlag){
//				cout<<"continue domains"<<endl;
				
				if( !smallMove ){
					if(!flag_loopmodeling)
						trial = RotationAndMoveToTerminal(xyz_dom, AlnInd, rot_point, trial);
					else
						trial = RotationAndMoveToNonLoopTerminal( xyz_dom, AlnInd, domboundaryLoopRange, FlenToDomNumRes, rot_point, trial);
				}
			}
			score = getEnergy.getCommonEnergy_6Dvec( xyz_dom, xyz_dom_CB, rot_point, trial, true );

			fe ++;
			
			if( BoltzmanDetermination( cost_commonE[i], score, 0.5) || score < num_dom*0.25 ){

				Etpl = getEnergy.getTotalEnergy_AllTpls_6Dvec( xyz_dom, xyz_dom_CB, rot_point, trial, xyz_dom_templates, templ_score, aveTplScore, true )
						+ wdist*getEnergy.getDistEnergy_6Dvec_sada(xyz_dom_CB, rot_point, distMeanMap, distVarianceMap, trial);
				if( !usingTpl || Etpl < cost_Etpl[i] ){
					for( int j=0; j<dim; j++ )
						transVec_2[i][j] = trial[j];
					
					costtemp_commonE[i] = score;
					costtemp_Etpl[i] = Etpl;
//					cout<<"Accept! Etpl = "<<Etpl<<endl;
				}
				else{
					for( int j=0; j<dim; j++ )
						transVec_2[i][j] = transVec_1[i][j];
					
					costtemp_commonE[i] = cost_commonE[i];
					costtemp_Etpl[i] = cost_Etpl[i];
				}
			}
			else{
				for( int j=0; j<dim; j++ )
					transVec_2[i][j] = transVec_1[i][j];
				
				costtemp_commonE[i] = cost_commonE[i];
				costtemp_Etpl[i] = cost_Etpl[i];
			}
		}
		
		for( int i=0; i<NP; i++ ){
			for( int j=0; j<dim; j++ )
				transVec_1[i][j] = transVec_2[i][j];
			cost_commonE[i] = costtemp_commonE[i];
			cost_Etpl[i] = costtemp_Etpl[i];
		}
		
		opti = minimum( cost_Etpl, NP );
		
		if( fabs(opti - Emin_Etpl ) < tolerance ) g++;
		else g = 0;
		
		if ( opti < Emin_Etpl ){
			Emin_Etpl = opti;
			best_Etpl = Best(cost_Etpl, NP);
		}
		G++;
	}
	
	double *cost_EtplForRank = new1DArr ( NP );
	for( int i = 0; i < NP; ++i){
		cost_EtplForRank[i] = cost_Etpl[i];
	}
	
	int *ind = quickSortAscendingInd( cost_EtplForRank, NP );	
	for(int i=0; i<NP; i++){
		int a = ind[i];
		
		for(int j=0; j<dim; j++){
			finalSolutions[i][j] = transVec_1[a][j];
		}
		if( i == 0 ){
			cout<<"Etot = "<<cost_Etpl[a]<<", Ecommon = "<<cost_commonE[a]<<endl;
		}
	}
	
	// free memory
	delete [] ind;
	ind = NULL;
	delete [] cost_EtplForRank;
	cost_EtplForRank = NULL;
	delete [] cost_commonE;
	cost_commonE = NULL;
	delete [] costtemp_commonE;
	costtemp_commonE = NULL;
	delete [] cost_Etpl;
	cost_Etpl = NULL;
	delete [] costtemp_Etpl;
	costtemp_Etpl = NULL;
	delete [] CRadapt;
	CRadapt = NULL;
	delete [] Fadapt;
	Fadapt = NULL;
	delete [] target;
	target = NULL;
	delete [] trial;
	trial = NULL;
	release2DArr( NP, transVec_1 );
	release2DArr( NP, transVec_2 );
	
	for(int i = 0; i < templateName.size(); ++i ){
		for( int d=0; d<num_dom; d++ ){
			int len_dom = AlnInd[d].size();
			release2DArr( len_dom, xyz_dom_templates[i][d] );
		}
		vector<double **>().swap( xyz_dom_templates[i] );
	}
	vector< vector<double **>>().swap(xyz_dom_templates);
	
	release2DArr( numseq, xyzCA );
	release2DArr( numseq, xyzCB );
	release2DArr( len_all, xyz_all );
	
	for(int i = 0; i < templateName.size(); ++i){
		release2DArr( numseq, xyz_CA_templates[i] );
	}
	vector<double **>().swap( xyz_CA_templates );
	
	for( int d=0; d<num_dom; d++ ){
		int len_dom = AlnInd[d].size();
		release2DArr( len_dom, xyz_dom[d] );
//		release2DArr( len_dom, xyz_dom_template[d] );
		release2DArr( len_dom, xyz_dom_CB[d] );
	}
	vector<double **>().swap( xyz_dom );
//	vector<double **>().swap( xyz_dom_template );
	vector<double **>().swap( xyz_dom_CB );
	
	releaseVecT1D< double > ( rot_point );
	vector<string>().swap( restype );
	
	return finalSolutions;
}

#endif