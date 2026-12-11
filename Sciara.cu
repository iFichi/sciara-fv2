#include "Sciara.h"
#include "cal2DBuffer.h"
#include "string.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(err) \
  if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
    exit(EXIT_FAILURE); \
  }

void allocateSubstates(Sciara *sciara)
{
  size_t size = (size_t)sciara->domain->rows * sciara->domain->cols;
  cudaError_t err;

  err = cudaMallocManaged(&sciara->substates->Sz, sizeof(double) * size); CUDA_CHECK(err);
  err = cudaMallocManaged(&sciara->substates->Sh, sizeof(double) * size); CUDA_CHECK(err);
  err = cudaMallocManaged(&sciara->substates->Sh_next, sizeof(double) * size); CUDA_CHECK(err);
  err = cudaMallocManaged(&sciara->substates->ST, sizeof(double) * size); CUDA_CHECK(err);
  err = cudaMallocManaged(&sciara->substates->ST_next, sizeof(double) * size); CUDA_CHECK(err);
  err = cudaMallocManaged(&sciara->substates->Sf, sizeof(double) * size * NUMBER_OF_OUTFLOWS); CUDA_CHECK(err);
  err = cudaMallocManaged(&sciara->substates->Mb, sizeof(uint8_t) * size); CUDA_CHECK(err);
  err = cudaMallocManaged(&sciara->substates->Mh_solid, sizeof(double) * size); CUDA_CHECK(err);

  // inizializzazione
  CUDA_CHECK(cudaMemset(sciara->substates->Sh, 0, sizeof(double) * size));
  CUDA_CHECK(cudaMemset(sciara->substates->Sh_next, 0, sizeof(double) * size));
  CUDA_CHECK(cudaMemset(sciara->substates->ST, 0, sizeof(double) * size));
  CUDA_CHECK(cudaMemset(sciara->substates->ST_next, 0, sizeof(double) * size));
  CUDA_CHECK(cudaMemset(sciara->substates->Sf, 0,
        sizeof(double) * size * NUMBER_OF_OUTFLOWS));
  CUDA_CHECK(cudaMemset(sciara->substates->Mb, 0,
        sizeof(uint8_t) * size));
  CUDA_CHECK(cudaMemset(sciara->substates->Mh_solid, 0,
        sizeof(double) * size));

  // sincronizza (importante prima di usare su CPU)
  CUDA_CHECK(cudaDeviceSynchronize());
}

void deallocateSubstates(Sciara *sciara)
{
  if (sciara->substates->Sz)        cudaFree(sciara->substates->Sz);
  if (sciara->substates->Sh)        cudaFree(sciara->substates->Sh);
  if (sciara->substates->Sh_next)   cudaFree(sciara->substates->Sh_next);
  if (sciara->substates->ST)        cudaFree(sciara->substates->ST);
  if (sciara->substates->ST_next)   cudaFree(sciara->substates->ST_next);
  if (sciara->substates->Sf)        cudaFree(sciara->substates->Sf);
  if (sciara->substates->Mb)        cudaFree(sciara->substates->Mb);
  if (sciara->substates->Mh_solid)  cudaFree(sciara->substates->Mh_solid);
}

void evaluatePowerLawParams(double PTvent, double PTsol, double value_sol, double value_vent, double &k1, double &k2)
{
  k2 = ( log10(value_vent) - log10(value_sol) ) / (PTvent - PTsol) ;
  k1 = log10(value_sol) - k2*(PTsol);
}

void simulationInitialize(Sciara* sciara)
{
  // declarations
  unsigned int maximum_number_of_emissions = 0;

  // reset the AC step
  sciara->simulation->step = 0;
  sciara->simulation->elapsed_time = 0;

  // determine maximum number of steps
  for (unsigned int i = 0; i < sciara->simulation->emission_rate.size(); i++)
    if (maximum_number_of_emissions < sciara->simulation->emission_rate[i].size())
      maximum_number_of_emissions = sciara->simulation->emission_rate[i].size();
  //maximum_steps_from_emissions = (int)(emission_time/Pclock*maximum_number_of_emissions);
  sciara->simulation->effusion_duration = sciara->simulation->emission_time * maximum_number_of_emissions;
  sciara->simulation->total_emitted_lava = 0;

  // define the morphology border
  makeBorder(sciara);

  // compute a, b (viscosity parameters) and c, d (shear-resistance parameters)
  evaluatePowerLawParams(
      sciara->parameters->PTvent, 
      sciara->parameters->PTsol, 
      sciara->parameters->Pr_Tsol,  
      sciara->parameters->Pr_Tvent,  
      sciara->parameters->a, 
      sciara->parameters->b);
  evaluatePowerLawParams(
      sciara->parameters->PTvent,
      sciara->parameters->PTsol,
      sciara->parameters->Phc_Tsol,
      sciara->parameters->Phc_Tvent,
      sciara->parameters->c,
      sciara->parameters->d);
}

int _Xi[] = {0, -1,  0,  0,  1, -1,  1,  1, -1}; // Xj: Moore neighborhood row coordinates (see below)
int _Xj[] = {0,  0, -1,  1,  0, -1, -1,  1,  1}; // Xj: Moore neighborhood col coordinates (see below)
void init(Sciara*& sciara)
{
  //CUDA_CHECK(cudaMallocManaged(&sciara, sizeof(Sciara)));
  //CUDA_CHECK(cudaMallocManaged(&sciara->domain, sizeof(Domain)));
  //CUDA_CHECK(cudaMallocManaged(&sciara->X, sizeof(NeighsRelativeCoords)));
  sciara = new Sciara;
  sciara->domain = new Domain;

  sciara->X = new NeighsRelativeCoords;  
  CUDA_CHECK(cudaMallocManaged(&sciara->X->Xi, sizeof(int) * MOORE_NEIGHBORS));
  CUDA_CHECK(cudaMallocManaged(&sciara->X->Xj, sizeof(int) * MOORE_NEIGHBORS));

  for (int n = 0; n < MOORE_NEIGHBORS; n++)
  {
    sciara->X->Xi[n] = _Xi[n];
    sciara->X->Xj[n] = _Xj[n];
  }

  //CUDA_CHECK(cudaMallocManaged(&sciara->substates, sizeof(Substates)));
  //CUDA_CHECK(cudaMallocManaged(&sciara->parameters, sizeof(Parameters)));
  //CUDA_CHECK(cudaMallocManaged(&sciara->simulation, sizeof(Simulation)));
  //CUDA_CHECK(cudaDeviceSynchronize());
  sciara->substates = new Substates; //Substates allocation is done when the confiugration is loaded
  sciara->parameters = new Parameters;
  sciara->simulation = new Simulation;
}

void finalize(Sciara*& sciara)
{
  deallocateSubstates(sciara);

  cudaFree(sciara->domain);
  cudaFree(sciara->X->Xi);
  cudaFree(sciara->X->Xj);
  cudaFree(sciara->X);
  cudaFree(sciara->substates);
  cudaFree(sciara->parameters);
  cudaFree(sciara->simulation);
  cudaFree(sciara);

  sciara = nullptr;
}

void makeBorder(Sciara *sciara) 
{
  int j, i;

  // first row
  i = 0;
  for (j = 0; j < sciara->domain->cols; j++)
    if (calGetMatrixElement(sciara->substates->Sz, sciara->domain->cols, i, j) >= 0)
      calSetMatrixElement(sciara->substates->Mb, sciara->domain->cols, i, j, 1);

  // last row
  i = sciara->domain->rows - 1;
  for (j = 0; j < sciara->domain->cols; j++)
    if (calGetMatrixElement(sciara->substates->Sz, sciara->domain->cols, i, j) >= 0)
      calSetMatrixElement(sciara->substates->Mb, sciara->domain->cols, i, j, 1);

  // first column
  j = 0;
  for (i = 0; i < sciara->domain->rows; i++)
    if (calGetMatrixElement(sciara->substates->Sz, sciara->domain->cols, i, j) >= 0)
      calSetMatrixElement(sciara->substates->Mb, sciara->domain->cols, i, j, 1);

  // last column
  j = sciara->domain->cols - 1;
  for (i = 0; i < sciara->domain->rows; i++)
    if (calGetMatrixElement(sciara->substates->Sz, sciara->domain->cols, i, j) >= 0)
      calSetMatrixElement(sciara->substates->Mb, sciara->domain->cols, i, j, 1);

  // the rest
  for (int i = 1; i < sciara->domain->rows - 1; i++)
    for (int j = 1; j < sciara->domain->cols - 1; j++)
      if (calGetMatrixElement(sciara->substates->Sz, sciara->domain->cols, i, j) >= 0) {
        for (int k = 1; k < MOORE_NEIGHBORS; k++)
          if (calGetMatrixElement(sciara->substates->Sz, sciara->domain->cols, i+sciara->X->Xi[k], j+sciara->X->Xj[k]) < 0)
          {
            calSetMatrixElement(sciara->substates->Mb, sciara->domain->cols, i, j, 1);
            break;
          }
      }
}
