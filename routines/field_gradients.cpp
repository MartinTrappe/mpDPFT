
#include <vector>
#include "field_gradients.h"
#include "../mpDPFT.h"

void DelField(vector<double> &InputField, int s, int method, datastruct &data){
    cout << "in del field" << endl;
	int n = data.EdgeLength;
	double a = data.Lattice[1]-data.Lattice[0], twoa = 2.*a, twelvea = 12.*a;
	//boundary regions are suppressed with data.RegularizationThreshold (if applicable)
	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
	for(int i=0;i<data.GridSize;i++) data.TmpField3[i] = InputField[i];

    if(IntegerElementQ(2,data.regularize) || (data.TaperOff && (method==4 || method==5)) ){
        //cout << "DelField: Suppress boundary region for differentiation" << endl;
		double maxInputFieldAtThreshold;
		int firstQ = 1;
		for(int i=0;i<data.GridSize;i++){
			if(ABS(Norm(data.VecAt[i])-data.edge*data.RegularizationThreshold)<2.*data.Deltax){//check field values on the sphere beyond which the field should be tapered off
				if(firstQ){ maxInputFieldAtThreshold = InputField[i]; firstQ = 0; }
				if(InputField[i]>maxInputFieldAtThreshold) maxInputFieldAtThreshold = InputField[i];
			}
		}
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++) data.TmpField3[i] -= maxInputFieldAtThreshold;//shift the whole field downward
		Regularize({{2}}, data.TmpField3, data.RegularizationThreshold, data);//and taper it off towards the box boundary
	}
  
    //   if(method==0){//five-point stencil derivative of InputField
    //     int I = data.EdgeLength; double a = data.Lattice[1]-data.Lattice[0], twoa = 2.*a, twelvea = 12.*a;
    //     #pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
    //     for(int i=0;i<I;i++){
    //       int index = i;
    //       int J = 1; if(data.DIM>1) J = I;
    //       for(int j=0;j<J;j++){
    // 	index = i*I+j;
    // 	int K = 1; if(data.DIM>2) K = I;
    // 	for(int k=0;k<K;k++){
    // 	  index = i*I*I+j*J+k;
    // 	  
    // 	  if(i==0 || i==I-1) data.TmpField1[index] = 0.;
    // 	  else if(i==1 || i==I-2) data.TmpField1[index] = (InputField[index+I]-InputField[index-I])/twoa;
    // 	  else data.TmpField1[index] = (-InputField[index+2*I] + 8.*InputField[index+I] - 8.*InputField[index-I] + InputField[index-2*I])/twelvea;
    //       
    // 	  if(j==0 || j==I-1) data.TmpField2[index] = 0.;
    // 	  else if(j==1 || j==I-2) data.TmpField2[index] = (InputField[index+1]-InputField[index-1])/twoa;
    // 	  else data.TmpField2[index] = (-InputField[index+2] + 8.*InputField[index+1] - 8.*InputField[index-1] + InputField[index-2])/twelvea;
    // 	}
    //       }
    //     }  
    //   }

	if(method>=0 && method<=3){//0: one-sided finite difference; 1-3: differentiating cubic (monotone) (akima) splines of InputField
		if(data.DIM==1){
			vector<double> X(n), F(n); double dummy;
			for(int i=0;i<n;i++){
				X[i] = data.VecAt[i][0];
				F[i] = data.TmpField3[i];	
			}
			spline1dinterpolant spline; real_1d_array x,f; x.setcontent(n, &(X[0])); f.setcontent(n, &(F[0]));
			if(method==1) spline1dbuildcubic(x, f, spline);
			else if(method==2) spline1dbuildmonotone(x, f, spline);
			else if(method==3) spline1dbuildakima(x, f, spline);//CAUTION: akima spline not working here ?
			if(method>0) for(int i=0;i<n;i++) spline1ddiff(spline,X[i],dummy,data.Dx[s][i],data.D2x[s][i]);
			else{
				if(method==0){
					for(int i=0;i<n-1;i++) data.Dx[s][i] = (F[i+1]-F[i])/a;
					data.Dx[s][n-1] = data.Dx[s][n-2];
					for(int i=0;i<n-1;i++) data.D2x[s][i] = (data.Dx[s][i+1]-data.Dx[s][i])/a;
					data.D2x[s][n-1] = 0.;
            /*	  if(i==0 || i==n-1) data.Dx[s][i] = 0.;
            else if(i==1 || i==n-2) data.Dx[s][i] = (F[i+1]-F[i-1])/twoa;
            else data.Dx[s][i] = (-F[i+2] + 8.*InputField[i+1] - 8.*InputField[i-1] + InputField[i-2])/twelvea;*/
				}
			}
		}
		else if(data.DIM==2){
			for(int direction = 0; direction<data.DIM;direction++){
				#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
				for(int i=0;i<n;i++){
					int index; vector<double> X(n), F(n); double dummy;
					for(int j=0;j<n;j++){
						if(direction==1) index = i*n+j; else if(direction==0) index = j*n+i;
						X[j] = data.VecAt[index][direction];
						F[j] = data.TmpField3[index];
					}
					spline1dinterpolant spline; real_1d_array x,f; x.setcontent(n, &(X[0])); f.setcontent(n, &(F[0]));
					if(method==1) spline1dbuildcubic(x, f, spline);
					else if(method==2) spline1dbuildmonotone(x, f, spline);
					else if(method==3) spline1dbuildakima(x, f, spline);//CAUTION: akima spline not working here ?
					if(method>0) for(int j=0;j<n;j++){
						if(direction==1) index = i*n+j; else if(direction==0) index = j*n+i;
						if(direction==1) spline1ddiff(spline,X[j],dummy,data.Dy[s][index],data.D2y[s][index]);
						else if(direction==0) spline1ddiff(spline,X[j],dummy,data.Dx[s][index],data.D2x[s][index]);
					}
					else{
						if(method==0){
							for(int j=0;j<n;j++){
								if(direction==1){
									index = i*n+j;
									if(j<n-1) data.Dy[s][index] = (F[j+1]-F[j])/a;		    
									else data.Dy[s][index] = (F[j]-F[j-1])/a;
								}
								else if(direction==0){
									index = j*n+i;
									if(j<n-1) data.Dx[s][index] = (F[j+1]-F[j])/a;		    
									else data.Dx[s][index] = (F[j]-F[j-1])/a;
								}
							}
							for(int j=0;j<n;j++){
								if(direction==1){
									index = i*n+j;
									if(j<n-1) data.D2y[s][index] = (data.Dy[s][i*n+j+1]-data.Dy[s][i*n+j])/a;		    
									else data.D2y[s][index] = 0.;
								}
								else if(direction==0){
									index = j*n+i;
									if(j<n-1) data.D2x[s][index] = (data.Dx[s][(j+1)*n+i]-data.Dx[s][j*n+i])/a;		    
									else data.D2x[s][index] = 0.;
								}
							}	      
						}
					}
				}
			}
		}
		else if(data.DIM==3){
			for(int direction = 0; direction<data.DIM;direction++){
				#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
				for(int i=0;i<n;i++){
					int index; vector<double> X(n), F(n); double dummy;
					for(int j=0;j<n;j++){
						for(int k=0;k<n;k++){
							if(direction==2) index = i*n*n+j*n+k; else if(direction==1) index = i*n*n+k*n+j; else if(direction==0) index = k*n*n+j*n+i;
							X[k] = data.VecAt[index][direction];
							F[k] = data.TmpField3[index];
						}
						spline1dinterpolant spline; real_1d_array x,f; x.setcontent(n, &(X[0])); f.setcontent(n, &(F[0]));
						if(method==1) spline1dbuildcubic(x, f, spline);
						else if(method==2) spline1dbuildmonotone(x, f, spline);
						else if(method==3) spline1dbuildakima(x, f, spline);//CAUTION: akima spline not working here ?
						if(method>0) for(int k=0;k<n;k++){
							if(direction==2) index = i*n*n+j*n+k; else if(direction==1) index = i*n*n+k*n+j; else if(direction==0) index = k*n*n+j*n+i;
							if(direction==2) spline1ddiff(spline,X[k],dummy,data.Dz[s][index],data.D2z[s][index]);
							else if(direction==1) spline1ddiff(spline,X[k],dummy,data.Dy[s][index],data.D2y[s][index]);
							else if(direction==0) spline1ddiff(spline,X[k],dummy,data.Dx[s][index],data.D2x[s][index]);
						}
						else{
							if(method==0){
								for(int k=0;k<n;k++){
									if(direction==2){
										index = i*n*n+j*n+k;
										if(k<n-1) data.Dz[s][index] = (F[k+1]-F[k])/a;		    
										else data.Dz[s][index] = (F[k]-F[k-1])/a;
									}
									else if(direction==1){
										index = i*n*n+k*n+j;
										if(k<n-1) data.Dy[s][index] = (F[k+1]-F[k])/a;		    
										else data.Dy[s][index] = (F[k]-F[k-1])/a;
									}
									else if(direction==0){
										index = k*n*n+j*n+i;
										if(k<n-1) data.Dx[s][index] = (F[k+1]-F[k])/a;		    
										else data.Dx[s][index] = (F[k]-F[k-1])/a;
									}
								}
								for(int k=0;k<n;k++){
									if(direction==2){
										index = i*n*n+j*n+k;
										if(k<n-1) data.D2z[s][index] = (data.Dz[s][i*n*n+j*n+k+1]-data.Dz[s][i*n*n+j*n+k])/a;		    
										else data.D2z[s][index] = 0.;
									}
									else if(direction==1){
										index = i*n*n+k*n+j;
										if(k<n-1) data.D2y[s][index] = (data.Dy[s][i*n*n+(k+1)*n+j]-data.Dy[s][i*n*n+k*n+j])/a;		    
										else data.D2y[s][index] = 0.;
									}
									else if(direction==0){
										index = k*n*n+j*n+i;
										if(k<n-1) data.D2x[s][index] = (data.Dx[s][(k+1)*n*n+j*n+i]-data.Dx[s][k*n*n+j*n+i])/a;		    
										else data.D2x[s][index] = 0.;
									}
								}	      
							}
						}	    
					}
				}
			}
		}
	}
	else if(method==4 || method==5){//differentiating InputField via FFT
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++){ data.ComplexField[i][0] = data.TmpField3[i]; data.ComplexField[i][1] = 0.; }
		fftParallel(FFTW_FORWARD, data);
		data.TmpComplexField = data.ComplexField;//Vtilde(kVec)
		for(int deriv=1;deriv<=2;deriv++){
			for(int j=0;j<data.DIM;j++){
				if(deriv>1 || j>0) data.ComplexField = data.TmpComplexField;
				#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
				for(int i=0;i<data.GridSize;i++){
					double fac; if(deriv==1) fac = -data.kVecAt[i][j]; else if(deriv==2) fac = -data.kVecAt[i][j]*data.kVecAt[i][j];
					data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac;
				}
				fftParallel(FFTW_BACKWARD, data);
				if(deriv==1){
					if(j==0) CopyComplexFieldToReal(data,data.Dx[s], data.ComplexField, 1, data.DIM, n);
					else if(j==1) CopyComplexFieldToReal(data,data.Dy[s], data.ComplexField, 1, data.DIM, n);
					else if(j==2) CopyComplexFieldToReal(data,data.Dz[s], data.ComplexField, 1, data.DIM, n);
				}
				else if(deriv==2){
					if(j==0) CopyComplexFieldToReal(data,data.D2x[s], data.ComplexField, 0, data.DIM, n);
					else if(j==1) CopyComplexFieldToReal(data,data.D2y[s], data.ComplexField, 0, data.DIM, n);
					else if(j==2) CopyComplexFieldToReal(data,data.D2z[s], data.ComplexField, 0, data.DIM, n);
				}
			}
		}
		if(data.FLAGS.vW || data.FLAGS.mos){//for sqrt density in vW-KEDF
          	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
          	for(int i=0;i<data.GridSize;i++){ data.ComplexField[i][0] = sqrt(POS(data.TmpField3[i])); data.ComplexField[i][1] = 0.; }
          	fftParallel(FFTW_FORWARD, data);
          	data.TmpComplexField = data.ComplexField;//Vtilde(kVec)
            for(int j=0;j<data.DIM;j++){
                if(j>0) data.ComplexField = data.TmpComplexField;
              	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
              	for(int i=0;i<data.GridSize;i++){
                	double fac = -data.kVecAt[i][j];
                	data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac;
              	}
              	fftParallel(FFTW_BACKWARD, data);
                if(j==0) CopyComplexFieldToReal(data,data.SqrtDenDx[s], data.ComplexField, 1, data.DIM, n);
                else if(j==1) CopyComplexFieldToReal(data,data.SqrtDenDy[s], data.ComplexField, 1, data.DIM, n);
                else if(j==2) CopyComplexFieldToReal(data,data.SqrtDenDz[s], data.ComplexField, 1, data.DIM, n);
            }
        }
	}
  
	if(method==5){//Stabilize derivatives via convolution
		SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.Dx[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data);
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
		fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.Dx[s], data.ComplexField, 0, data.DIM, n);

        if(data.FLAGS.vW || data.FLAGS.mos){
          	SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.SqrtDenDx[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data);
          	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
          	for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
          	fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.SqrtDenDx[s], data.ComplexField, 0, data.DIM, n);
        }

		SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.D2x[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data); 
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
		fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.D2x[s], data.ComplexField, 0, data.DIM, n);

		if(data.DIM>1){
			SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.Dy[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data);
			#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
			for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
			fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.Dy[s], data.ComplexField, 0, data.DIM, n);

            if(data.FLAGS.vW){
              	SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.SqrtDenDy[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data);
              	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
              	for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
              	fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.SqrtDenDy[s], data.ComplexField, 0, data.DIM, n);
            }

			SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.D2y[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data);
			#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
			for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
			fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.D2y[s], data.ComplexField, 0, data.DIM, n);       
		}
		if(data.DIM>2){
			SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.Dz[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data);
			#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
			for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
			fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.Dz[s], data.ComplexField, 0, data.DIM, n);

            if(data.FLAGS.vW){
              	SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.SqrtDenDz[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data);
              	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
              	for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
              	fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.SqrtDenDz[s], data.ComplexField, 0, data.DIM, n);
            }

			SetComplexField(data,data.ComplexField, data.DIM, n, 0., 0.); CopyRealFieldToComplex(data,data.ComplexField, data.D2z[s], 0, data.DIM, n); fftParallel(FFTW_FORWARD, data);
			#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
			for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
			fftParallel(FFTW_BACKWARD, data); CopyComplexFieldToReal(data,data.D2z[s], data.ComplexField, 0, data.DIM, n);      
		}    
	} 
  
	//cout << "first and second derivatives calculated" << endl;
  
	SetField(data,data.GradSquared[s], data.DIM, n, 0.);
	FieldProductToTmpField1(data.Dx[s], data.Dx[s], data); AddField(data,data.GradSquared[s], data.TmpField1, data.DIM, n);
	if(data.DIM>1){ FieldProductToTmpField1(data.Dy[s], data.Dy[s], data); AddField(data,data.GradSquared[s], data.TmpField1, data.DIM, n); }
	if(data.DIM>2){ FieldProductToTmpField1(data.Dz[s], data.Dz[s], data); AddField(data,data.GradSquared[s], data.TmpField1, data.DIM, n); }

	if(data.FLAGS.vW){
      	SetField(data,data.SqrtDenGradSquared[s], data.DIM, n, 0.);
      	FieldProductToTmpField1(data.SqrtDenDx[s],data.SqrtDenDx[s],data); AddField(data,data.SqrtDenGradSquared[s], data.TmpField1, data.DIM, n);
      	FieldProductToTmpField1(data.SqrtDenDy[s],data.SqrtDenDy[s],data); AddField(data,data.SqrtDenGradSquared[s], data.TmpField1, data.DIM, n);
      	FieldProductToTmpField1(data.SqrtDenDz[s],data.SqrtDenDz[s],data); AddField(data,data.SqrtDenGradSquared[s], data.TmpField1, data.DIM, n);
    }
  
	SetField(data,data.Laplacian[s], data.DIM, n, 0.);
	AddField(data,data.Laplacian[s], data.D2x[s], data.DIM, n);
	if(data.DIM>1) AddField(data,data.Laplacian[s], data.D2y[s], data.DIM, n); 
	if(data.DIM>2) AddField(data,data.Laplacian[s], data.D2z[s], data.DIM, n);
  
	//cout << "gradients and laplacian stored" << endl;
  
	if(method==5){//Stabilize GradSquared, SqrtDenGradSquared, and Laplacian via convolution
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++){ data.ComplexField[i][0] = data.GradSquared[s][i]; data.ComplexField[i][1] = 0.; }
		fftParallel(FFTW_FORWARD, data);
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
		fftParallel(FFTW_BACKWARD, data);
		CopyComplexFieldToReal(data,data.GradSquared[s], data.ComplexField, 0, data.DIM, n);
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++) data.GradSquared[s][i] = POS(data.GradSquared[s][i]);

        if(data.FLAGS.vW){
          	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
          	for(int i=0;i<data.GridSize;i++){ data.ComplexField[i][0] = data.SqrtDenGradSquared[s][i]; data.ComplexField[i][1] = 0.; }
          	fftParallel(FFTW_FORWARD, data);
          	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
          	for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
          	fftParallel(FFTW_BACKWARD, data);
          	CopyComplexFieldToReal(data,data.SqrtDenGradSquared[s], data.ComplexField, 0, data.DIM, n);
          	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
          	for(int i=0;i<data.GridSize;i++) data.SqrtDenGradSquared[s][i] = POS(data.SqrtDenGradSquared[s][i]);
        }

		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++){ data.ComplexField[i][0] = data.Laplacian[s][i]; data.ComplexField[i][1] = 0.; }
		fftParallel(FFTW_FORWARD, data);
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++){ double fac = EXP(data.ConvolutionSigma*Norm2(data.kVecAt[i])); data.ComplexField[i][0] *= fac; data.ComplexField[i][1] *= fac; }
		fftParallel(FFTW_BACKWARD, data);
		CopyComplexFieldToReal(data,data.Laplacian[s], data.ComplexField, 0, data.DIM, n);
	}
  
}

static inline void deriv6_line(const vector<double>& F, int n, double a, bool periodic,
                            vector<double>& D1, vector<double>& D2)
{
    auto at = [&](int k) -> double {
        if (periodic) return F[((k % n) + n) % n];
        if (k < 0)  return F[0];       // ghost points clamped to edge value
        if (k >= n) return F[n-1];
        return F[k];
    };
    const double ia1 = 1.0 / (60.0 * a);
    const double ia2 = 1.0 / (180.0 * a * a);
    for (int k = 0; k < n; k++) {
        D1[k] = (-at(k-3) + 9.*at(k-2) - 45.*at(k-1)
                + 45.*at(k+1) - 9.*at(k+2) + at(k+3)) * ia1;
        D2[k] = ( 2.*at(k-3) - 27.*at(k-2) + 270.*at(k-1) - 490.*at(k)
                + 270.*at(k+1) - 27.*at(k+2) + 2.*at(k+3)) * ia2;
    }
}

void laplacian3d(const vector<double>& field, vector<double>& out,
                        int n, double a, bool periodic)
{
    std::fill(out.begin(), out.end(), 0.);
    for (int direction = 0; direction < 3; direction++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            vector<double> F(n), D1(n), D2(n);
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {
                    int index;
                    if      (direction == 2) index = i*n*n + j*n + k;
                    else if (direction == 1) index = i*n*n + k*n + j;
                    else                     index = k*n*n + j*n + i;
                    F[k] = field[index];
                }
                deriv6_line(F, n, a, periodic, D1, D2);

                for (int k = 0; k < n; k++) {
                    int index;
                    if      (direction == 2) index = i*n*n + j*n + k;
                    else if (direction == 1) index = i*n*n + k*n + j;
                    else                     index = k*n*n + j*n + i;
                    out[index] += D2[k];      // each (i,j,k) in a given direction is written by exactly one thread
                }
            }
        }
    }
}

void DelSqrtField(vector<double> &InputField, int s, int method, datastruct &data){
    int n = data.EdgeLength;
	double a = data.Lattice[1]-data.Lattice[0], twoa = 2.*a, twelvea = 12.*a;
    cout << "Running sqrt del with lattice spacing " << a << endl;
	//boundary regions are suppressed with data.RegularizationThreshold (if applicable)
	#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
	for(int i=0;i<data.GridSize;i++) data.TmpField3[i] = InputField[i];

    if(IntegerElementQ(2,data.regularize) || (data.TaperOff && (method==4 || method==5)) ){
        //cout << "DelField: Suppress boundary region for differentiation" << endl;
		double maxInputFieldAtThreshold;
		int firstQ = 1;
		for(int i=0;i<data.GridSize;i++){
			if(ABS(Norm(data.VecAt[i])-data.edge*data.RegularizationThreshold)<2.*data.Deltax){//check field values on the sphere beyond which the field should be tapered off
				if(firstQ){ maxInputFieldAtThreshold = InputField[i]; firstQ = 0; }
				if(InputField[i]>maxInputFieldAtThreshold) maxInputFieldAtThreshold = InputField[i];
			}
		}
		#pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
		for(int i=0;i<data.GridSize;i++) data.TmpField3[i] -= maxInputFieldAtThreshold;//shift the whole field downward
		Regularize({{2}}, data.TmpField3, data.RegularizationThreshold, data);//and taper it off towards the box boundary
	}
    vector<double> X(n), F(n); double dummy;

    if(data.DIM==1){
        for(int i=0;i<n;i++){
            X[i] = data.VecAt[i][0];
            F[i] = sqrt(POS(data.TmpField3[i]));	
        }
        spline1dinterpolant spline; real_1d_array x,f; x.setcontent(n, &(X[0])); f.setcontent(n, &(F[0]));
        if(method==1) spline1dbuildcubic(x, f, spline);
        else if(method==2) spline1dbuildmonotone(x, f, spline);
        else if(method==3) spline1dbuildakima(x, f, spline);//CAUTION: akima spline not working here ?
        if(method>0) for(int i=0;i<n;i++) spline1ddiff(spline,X[i],dummy,data.SqrtDenDx[s][i],data.SqrtDenD2x[s][i]);
        else{
            if(method==0){
                for(int i=0;i<n-1;i++) data.SqrtDenDx[s][i] = (F[i+1]-F[i])/a;
                data.SqrtDenDx[s][n-1] = data.SqrtDenDx[s][n-2];
                for(int i=0;i<n-1;i++) data.SqrtDenD2x[s][i] = (data.SqrtDenDx[s][i+1]-data.SqrtDenDx[s][i])/a;
                data.SqrtDenD2x[s][n-1] = 0.;
        /*	  if(i==0 || i==n-1) data.Dx[s][i] = 0.;
        else if(i==1 || i==n-2) data.Dx[s][i] = (F[i+1]-F[i-1])/twoa;
        else data.Dx[s][i] = (-F[i+2] + 8.*InputField[i+1] - 8.*InputField[i-1] + InputField[i-2])/twelvea;*/
            }
        }
    }
    else if(data.DIM==2){
        for(int direction = 0; direction<data.DIM;direction++){
            #pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
            for(int i=0;i<n;i++){
                int index; vector<double> X(n), F(n); double dummy;
                for(int j=0;j<n;j++){
                    if(direction==1) index = i*n+j; else if(direction==0) index = j*n+i;
                    X[j] = data.VecAt[index][direction];
                    F[j] = sqrt(POS(data.TmpField3[index]));
                }
                spline1dinterpolant spline; real_1d_array x,f; x.setcontent(n, &(X[0])); f.setcontent(n, &(F[0]));
                if(method==1) spline1dbuildcubic(x, f, spline);
                else if(method==2) spline1dbuildmonotone(x, f, spline);
                else if(method==3) spline1dbuildakima(x, f, spline);//CAUTION: akima spline not working here ?
                if(method>0) for(int j=0;j<n;j++){
                    if(direction==1) index = i*n+j; else if(direction==0) index = j*n+i;
                    if(direction==1) spline1ddiff(spline,X[j],dummy,data.SqrtDenDy[s][index],data.SqrtDenD2y[s][index]);
                    else if(direction==0) spline1ddiff(spline,X[j],dummy,data.SqrtDenDx[s][index],data.SqrtDenD2x[s][index]);
                }
                else{
                    if(method==0){
                        for(int j=0;j<n;j++){
                            if(direction==1){
                                index = i*n+j;
                                if(j<n-1) data.SqrtDenDy[s][index] = (F[j+1]-F[j])/a;		    
                                else data.SqrtDenDy[s][index] = (F[j]-F[j-1])/a;
                            }
                            else if(direction==0){
                                index = j*n+i;
                                if(j<n-1) data.SqrtDenDx[s][index] = (F[j+1]-F[j])/a;		    
                                else data.SqrtDenDx[s][index] = (F[j]-F[j-1])/a;
                            }
                        }
                        for(int j=0;j<n;j++){
                            if(direction==1){
                                index = i*n+j;
                                if(j<n-1) data.SqrtDenD2y[s][index] = (data.SqrtDenDy[s][i*n+j+1]-data.SqrtDenDy[s][i*n+j])/a;		    
                                else data.SqrtDenD2y[s][index] = 0.;
                            }
                            else if(direction==0){
                                index = j*n+i;
                                if(j<n-1) data.SqrtDenD2x[s][index] = (data.SqrtDenDx[s][(j+1)*n+i]-data.SqrtDenDx[s][j*n+i])/a;		    
                                else data.SqrtDenD2x[s][index] = 0.;
                            }
                        }	      
                    }
                }
            }
        }
    }
    else if(data.DIM==3){
        /*for(int direction = 0; direction<data.DIM;direction++){
            #pragma omp parallel for schedule(dynamic) if(data.ompThreads>1)
            for(int i=0;i<n;i++){
                int index; vector<double> X(n), F(n); double dummy;
                for(int j=0;j<n;j++){
                    for(int k=0;k<n;k++){
                        if(direction==2) index = i*n*n+j*n+k; else if(direction==1) index = i*n*n+k*n+j; else if(direction==0) index = k*n*n+j*n+i;
                        X[k] = data.VecAt[index][direction];
                        F[k] = sqrt(POS(data.TmpField3[index]));
                    }
                    spline1dinterpolant spline; real_1d_array x,f; x.setcontent(n, &(X[0])); f.setcontent(n, &(F[0]));
                    if(method==1) spline1dbuildcubic(x, f, spline);
                    else if(method==2) spline1dbuildmonotone(x, f, spline);
                    else if(method==3) spline1dbuildakima(x, f, spline);//CAUTION: akima spline not working here ?
                    if(method>0) {
                        for(int k=0;k<n;k++){

                            if(direction==2) index = i*n*n+j*n+k; else if(direction==1) index = i*n*n+k*n+j; else if(direction==0) index = k*n*n+j*n+i;
                            if(direction==2) spline1ddiff(spline,X[k],dummy,data.SqrtDenDz[s][index],data.SqrtDenD2z[s][index]);
                            else if(direction==1) spline1ddiff(spline,X[k],dummy,data.SqrtDenDy[s][index],data.SqrtDenD2y[s][index]);
                            else if(direction==0) {
                                spline1ddiff(spline,X[k],dummy,data.SqrtDenDx[s][index],data.SqrtDenD2x[s][index]);
                            }

                        }
                    }
                    else{
                        if(method==0){
                            for(int k=0;k<n;k++){
                                if(direction==2){
                                    index = i*n*n+j*n+k;
                                    if(k<n-1) data.SqrtDenDz[s][index] = (F[k+1]-F[k])/a;		    
                                    else data.SqrtDenDz[s][index] = (F[k]-F[k-1])/a;
                                }
                                else if(direction==1){
                                    index = i*n*n+k*n+j;
                                    if(k<n-1) data.SqrtDenDy[s][index] = (F[k+1]-F[k])/a;		    
                                    else data.SqrtDenDy[s][index] = (F[k]-F[k-1])/a;
                                }
                                else if(direction==0){
                                    index = k*n*n+j*n+i;
                                    if(k<n-1) data.SqrtDenDx[s][index] = (F[k+1]-F[k])/a;		    
                                    else data.SqrtDenDx[s][index] = (F[k]-F[k-1])/a;
                                }
                            }
                            for(int k=0;k<n;k++){
                                if(direction==2){
                                    index = i*n*n+j*n+k;
                                    if(k<n-1) data.SqrtDenD2z[s][index] = (data.SqrtDenDz[s][i*n*n+j*n+k+1]-data.SqrtDenDz[s][i*n*n+j*n+k])/a;		    
                                    else data.SqrtDenD2z[s][index] = 0.;
                                }
                                else if(direction==1){
                                    index = i*n*n+k*n+j;
                                    if(k<n-1) data.SqrtDenD2y[s][index] = (data.SqrtDenDy[s][i*n*n+(k+1)*n+j]-data.SqrtDenDy[s][i*n*n+k*n+j])/a;		    
                                    else data.SqrtDenD2y[s][index] = 0.;
                                }
                                else if(direction==0){
                                    index = k*n*n+j*n+i;
                                    if(k<n-1) data.SqrtDenD2x[s][index] = (data.SqrtDenDx[s][(k+1)*n*n+j*n+i]-data.SqrtDenDx[s][k*n*n+j*n+i])/a;		    
                                    else data.SqrtDenD2x[s][index] = 0.;
                                }
                            }	      
                        }
                    }	    
                }
            }
        }*/
        // ---------- 6th-order centered first and second derivative on a uniform line ----------
        const bool   periodic = false;          // true for a periodic box

        const double nmin     = 1.e-4;   // density floor

        for (int direction = 0; direction < data.DIM; direction++) {
            #pragma omp parallel for schedule(static) if(data.ompThreads>1)
            for (int i = 0; i < n; i++) {
                vector<double> F(n), D1(n), D2(n);
                for (int j = 0; j < n; j++) {

                    // gather one line along 'direction'
                    for (int k = 0; k < n; k++) {
                        int index;
                        if      (direction == 2) index = i*n*n + j*n + k;
                        else if (direction == 1) index = i*n*n + k*n + j;
                        else                     index = k*n*n + j*n + i;
                        double nn = data.TmpField3[index];
                        F[k] = sqrt(sqrt(nn*nn + nmin*nmin));   // smooth floor for u = sqrt(n)
                    }

                    deriv6_line(F, n, a, periodic, D1, D2);

                    // scatter back
                    for (int k = 0; k < n; k++) {
                        int index;
                        if (direction == 2) {
                            index = i*n*n + j*n + k;
                            data.SqrtDenDz[s][index]  = D1[k];
                            data.SqrtDenD2z[s][index] = D2[k];
                        } else if (direction == 1) {
                            index = i*n*n + k*n + j;
                            data.SqrtDenDy[s][index]  = D1[k];
                            data.SqrtDenD2y[s][index] = D2[k];
                        } else {
                            index = k*n*n + j*n + i;
                            data.SqrtDenDx[s][index]  = D1[k];
                            data.SqrtDenD2x[s][index] = D2[k];
                        }
                    }
                }
            }
        }
    }
}