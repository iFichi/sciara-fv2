#include "Sciara.h"
#include "io.h"
#include "util.hpp"
#include <stdint.h>
#include <thrust/device_vector.h>

// ----------------------------------------------------------------------------
// I/O parameters used to index argv[]
// ----------------------------------------------------------------------------
#define INPUT_PATH_ID          1
#define OUTPUT_PATH_ID         2
#define MAX_STEPS_ID           3
#define REDUCE_INTERVL_ID      4
#define THICKNESS_THRESHOLD_ID 5
#define BLOCK_SIZE_D0_ID       6
#define BLOCK_SIZE_D1_ID       7

// ----------------------------------------------------------------------------
// computing kernels, aka elementary processes in the XCA terminology
// ----------------------------------------------------------------------------
void emitLava(Sciara *sciara) {
  int i, j;
  double h = 0.0, h_vent = 0.0;

  for (size_t k = 0; k < sciara->simulation->vent.size(); k++) {
    i = sciara->simulation->vent[k].y();
    j = sciara->simulation->vent[k].x();
    h = sciara->substates->Sh[i * sciara->domain->cols + j];
    h_vent = sciara->simulation->vent[k].thickness(
        sciara->simulation->elapsed_time, 
        sciara->parameters->Pclock, 
        sciara->simulation->emission_time, 
        sciara->parameters->Pac);

    sciara->substates->Sh[i * sciara->domain->cols + j] = h + h_vent;
    sciara->substates->ST[i * sciara->domain->cols + j] = sciara->parameters->PTvent;
  }
}


void set_host_device_emission(host_device_localized_emission *host_device_emissions, Sciara *sciara) 
{
  for (size_t k = 0; k < sciara->simulation->vent.size(); k++) {
    host_device_emissions[k].x = sciara->simulation->vent[k].x();
    host_device_emissions[k].y = sciara->simulation->vent[k].y();
    host_device_emissions[k].h_vent = sciara->simulation->vent[k].thickness(
                                                                  sciara->simulation->elapsed_time, 
                                                                  sciara->parameters->Pclock, 
                                                                  sciara->simulation->emission_time, 
                                                                  sciara->parameters->Pac);
  }
}


__global__ 
void emit_lava_kernel(
  double *Sh, 
  double *ST, 
  host_device_localized_emission *emissions, 
  int num_vents, 
  double PTvent, int cols) 
{
  int i, j;
  double h, h_vent;
  
  for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < num_vents; k += blockDim.x * gridDim.x) 
  {
    i = emissions[k].y;
    j = emissions[k].x;

    h = Sh[i * cols + j];
    h_vent = emissions[k].h_vent;

    Sh[i * cols + j] = h + h_vent;    
    ST[i * cols + j] = PTvent;
  }
}


__global__
void outflows_kernel(
    int rows,
    int cols,
    const double* Sh,
    const double* Sz,
    const double* ST,
    double* Sf,
    const int* Xi,
    const int* Xj,
    double a, double b,
    double c, double d,
    double Pc)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= rows || j >= cols)
        return;

    extern __shared__ double S[];
    double* Sz_shared = S;
    double* Sh_shared = (double*) &S[blockDim.x * blockDim.y];

    Sz_shared[threadIdx.y * blockDim.x + threadIdx.x] = Sz[cols * i + j];
    Sh_shared[threadIdx.y * blockDim.x + threadIdx.x] = Sh[cols * i + j];
    __syncthreads();

    int This_tile_start_point_x = blockIdx.x * blockDim.x;
    int Next_tile_start_point_x = (blockIdx.x + 1) * blockDim.x;
    int This_tile_start_point_y = blockIdx.y * blockDim.y;
    int Next_tile_start_point_y = (blockIdx.y + 1) * blockDim.y;

    double h0 = Sh_shared[threadIdx.y * blockDim.x + threadIdx.x];
    if (h0 <= 0.0)
        return;

    double sz0 = Sz_shared[threadIdx.y * blockDim.x + threadIdx.x];
    double T   = ST[i * cols + j];

    double rr = pow(10.0, a + b * T);
    double hc = pow(10.0, c + d * T);
    double w  = Pc;

    double H[MOORE_NEIGHBORS];
    unsigned char eliminated[MOORE_NEIGHBORS];

    H[0] = sz0;
    eliminated[0] = 0;

    double central_level = sz0 + h0;

    for (int k = 1; k < MOORE_NEIGHBORS; k++)
    {
        int ni = i + Xi[k];
        int nj = j + Xj[k];

        if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
        {
            eliminated[k] = 1;
            continue;
        }

        double sz, hk;
        if ( ni >= This_tile_start_point_y 
          && ni < Next_tile_start_point_y  
          && nj >= This_tile_start_point_x 
          && nj < Next_tile_start_point_x) 
        {    
            sz = Sz_shared[(threadIdx.y + Xi[k]) * blockDim.x + (threadIdx.x + Xj[k])];
            hk = Sh_shared[(threadIdx.y + Xi[k]) * blockDim.x + (threadIdx.x + Xj[k])];
        }
        else
        {   
            sz = Sz[ni * cols + nj];
            hk = Sh[ni * cols + nj];
        }

        double z = (k < VON_NEUMANN_NEIGHBORS)
            ? sz
            : sz0 - (sz0 - sz) * 0.7071067811865475; // sqrt(2)/2 = 0.7071067811865475
            

        double neighbor_level = z + hk;

        if (central_level > neighbor_level)
        {
            H[k] = neighbor_level;
            eliminated[k] = 0;
        }
        else
            eliminated[k] = 1;
    }

    double avg;
    int counter;
    unsigned char loop;

    do {
        loop = 0;
        avg = h0;
        counter = 0;

        for (int k = 0; k < MOORE_NEIGHBORS; k++)
            if (!eliminated[k])
            {
                avg += H[k];
                counter++;
            }

        if (counter)
            avg /= (double)counter;

        for (int k = 0; k < MOORE_NEIGHBORS; k++)
            if (!eliminated[k] && avg <= H[k])
            {
                eliminated[k] = 1;
                loop = 1;
            }

    } while (loop);


    for (int k = 1; k < MOORE_NEIGHBORS; k++)
    {
        int ni = i + Xi[k];
        int nj = j + Xj[k];

        if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
            continue;

        double sz, hk;
        if ( ni >= This_tile_start_point_y 
          && ni < Next_tile_start_point_y  
          && nj >= This_tile_start_point_x 
          && nj < Next_tile_start_point_x) 
        { 
            sz = Sz_shared[(threadIdx.y + Xi[k]) * blockDim.x + (threadIdx.x + Xj[k])];
            hk = Sh_shared[(threadIdx.y + Xi[k]) * blockDim.x + (threadIdx.x + Xj[k])];
        }
        else
        {
            sz = Sz[ni * cols + nj];
            hk = Sh[ni * cols + nj];
        }

        double z = (k < VON_NEUMANN_NEIGHBORS)
            ? sz
            : sz0 - (sz0 - sz) * 0.7071067811865475; // sqrt(2)/2 = 0.7071067811865475

        double delta = central_level - (z + hk);
        double cos_theta = w / sqrt(w * w + delta * delta);

        double out = (!eliminated[k] && h0 > hc * cos_theta)
            ? rr * (avg - H[k])
            : 0.0;

        Sf[(k - 1) * rows * cols + i * cols + j] = out;
    }
}


__global__
void massBalance_kernel(
    int rows,
    int cols,
    const double* Sh,
    const double* ST,
    const double* Sf,
    double* Sh_next,
    double* ST_next,
    const int* Xi,
    const int* Xj)
{    
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < 0 || i >= rows || j < 0 || j >= cols)
        return;
    
    extern __shared__ double S[];
    double* ST_shared = S;

    ST_shared[threadIdx.y * blockDim.x + threadIdx.x] = ST[cols * i + j];
    __syncthreads();

    // inflow mapping (opposites of Moore's neighbors)
    const uint8_t inflowsIndices[NUMBER_OF_OUTFLOWS] = {3,2,1,0,6,7,4,5};

    double h  = Sh[i * cols + j];
    double T  = ST_shared[threadIdx.y * blockDim.x + threadIdx.x]; // ST[i * cols + j];

    double h_next = h;
    double T_next = h * T;

    for (int n = 1; n < MOORE_NEIGHBORS; n++) {
        int ni = i + Xi[n];
        int nj = j + Xj[n];

        if (ni < 0 || nj < 0 || ni >= rows || nj >= cols)
            continue;

        int This_tile_start_point_x = blockIdx.x * blockDim.x;
        int Next_tile_start_point_x = (blockIdx.x + 1) * blockDim.x;
        int This_tile_start_point_y = blockIdx.y * blockDim.y;
        int Next_tile_start_point_y = (blockIdx.y + 1) * blockDim.y;
    
        double T_in;
        if ( ni >= This_tile_start_point_y && ni < Next_tile_start_point_y \
          && nj >= This_tile_start_point_x && nj < Next_tile_start_point_x )
            T_in = ST_shared[(threadIdx.y + Xi[n]) * blockDim.x + (threadIdx.x + Xj[n])];
        else
            T_in = ST[ni * cols + nj];

        double h_in = Sf[inflowsIndices[n - 1] * rows * cols + ni * cols + nj];

        double h_out = Sf[(n - 1) * rows * cols + i * cols + j];

        h_next += h_in - h_out;
        T_next += (h_in * T_in - h_out * T);
    }

    if (h_next > 0.0) {
        T_next /= h_next;
        ST_next[i * cols + j] = T_next;
        Sh_next[i * cols + j] = h_next;
    }
}


__global__
void temperatureDrop_kernel(
    int rows,
    int cols,
    double* Sz,
    double* Sh,
    double* ST,
    const uint8_t* Mb,
    double* Mh_solid,
    double Pepsilon,
    double Psigma,
    double Pclock,
    double Pcool,
    double Prho,
    double Pcv,
    double Pac,
    double PTsol)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= rows || j >= cols)
        return;

    double z = Sz[i * cols + j];
    double h = Sh[i * cols + j];
    double T = ST[i * cols + j];

    if (h > 0.0 && Mb[i * cols + j] == 0.0)
    {
        double T3 = T * T * T;

        double aus = 1.0 +
            (3.0 * T3 * Pepsilon * Psigma * Pclock * Pcool) /
            (Prho * Pcv * h * Pac);

        double nT = T / cbrt(aus);   // faster than pow(aus,1/3)

        if (nT > PTsol) // no solidification
            ST[i * cols + j] = nT;
        else // solidification
        {
            Sz[i * cols + j] = z + h;
            Sh[i * cols + j] = 0.0;
            ST[i * cols + j] = PTsol;

            double old_solid = Mh_solid[i * cols + j];
            Mh_solid[i * cols + j] = old_solid + h;
        }
    }
}


__global__
void boundaryConditions_kernel(
    int rows,
    int cols,
    double* Sh,
    double* ST,
    const uint8_t* Mb)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= rows || j >= cols)
        return;

    if (Mb[i * cols + j] != 0)
    {
        Sh[i * cols + j] = 0.0;
        ST[i * cols + j] = 0.0;
    }
}

// ----------------------------------------------------------------------------
// Function main()
// ----------------------------------------------------------------------------
void swap(double *&ptr1, double *&ptr2) {
  double *tmp = ptr1;
  ptr1 = ptr2;
  ptr2 = tmp;
}

int main(int argc, char **argv)
{
  Sciara *sciara;
  init(sciara);

  // Input data
  int max_steps = atoi(argv[MAX_STEPS_ID]);
  loadConfiguration(argv[INPUT_PATH_ID], sciara);

  // Host Device emissions (a C array of host_device_localized_emission structure objects specific to CUDA implementation)
  host_device_localized_emission *host_device_emissions;
  cudaMallocManaged(&host_device_emissions, sciara->simulation->vent.size() * sizeof(struct host_device_localized_emission));
  cudaDeviceSynchronize();

  // simulation initialization and loop
  double total_current_lava = -1;
  simulationInitialize(sciara);

  int block_size_d0 = atoi(argv[BLOCK_SIZE_D0_ID]);
  int block_size_d1 = atoi(argv[BLOCK_SIZE_D1_ID]);
  dim3 block_size(block_size_d0, block_size_d1, 1);
  dim3 grid_size(ceil(sciara->domain->cols/(float)(block_size.x)), ceil(sciara->domain->rows/(float)(block_size.y)), 1);
  int shmem_size_fc = 2 * block_size.x * block_size.y * sizeof(double);
  int shmem_size_wu = 1 * block_size.x * block_size.y * sizeof(double);

  util::Timer cl_timer;
  int reduceInterval = atoi(argv[REDUCE_INTERVL_ID]);
  double thickness_threshold = atof(argv[THICKNESS_THRESHOLD_ID]);
  while (
       (max_steps > 0 && sciara->simulation->step < max_steps) 
    || (sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration) 
    || (total_current_lava == -1 || total_current_lava > thickness_threshold)
  )
  {
    sciara->simulation->elapsed_time += sciara->parameters->Pclock;
    sciara->simulation->step++;

    // Apply emitLava funkernel and update the Sh and ST state variables
    set_host_device_emission(host_device_emissions, sciara);
    emit_lava_kernel<<<1, 64>>>(
        sciara->substates->Sh, sciara->substates->ST, 
        host_device_emissions, sciara->simulation->vent.size(), 
        sciara->parameters->PTvent, sciara->domain->cols
    );
    
    // Apply the outflows kernel to the whole domain
    outflows_kernel<<<grid_size, block_size, shmem_size_fc>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sh,
        sciara->substates->Sz,
        sciara->substates->ST,
        sciara->substates->Sf,
        sciara->X->Xi,
        sciara->X->Xj,
        sciara->parameters->a, sciara->parameters->b,
        sciara->parameters->c, sciara->parameters->d,
        sciara->parameters->Pc
    );
    
    // Apply the massBalance mass balance kernel to the whole domain and update the Sh and ST state variables
    massBalance_kernel<<<grid_size, block_size, shmem_size_wu>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sh,
        sciara->substates->ST,
        sciara->substates->Sf,
        sciara->substates->Sh_next,
        sciara->substates->ST_next,
        sciara->X->Xi,
        sciara->X->Xj
    );
    //cudaDeviceSynchronize();
    swap(sciara->substates->Sh, sciara->substates->Sh_next);
    swap(sciara->substates->ST, sciara->substates->ST_next);

    // Apply the temperatureDrop kernel to the whole domain
    temperatureDrop_kernel<<<grid_size, block_size>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sz,
        sciara->substates->Sh,
        sciara->substates->ST,
        sciara->substates->Mb,
        sciara->substates->Mh_solid,
        sciara->parameters->Pepsilon,
        sciara->parameters->Psigma,
        sciara->parameters->Pclock,
        sciara->parameters->Pcool,
        sciara->parameters->Prho,
        sciara->parameters->Pcv,
        sciara->parameters->Pac,
        sciara->parameters->PTsol
    );

    // Apply the boundaryConditions kernel to the whole domain and update the Sh and ST state variables
    boundaryConditions_kernel<<<grid_size, block_size>>>(
        sciara->domain->rows, sciara->domain->cols,
        sciara->substates->Sh,
        sciara->substates->ST,
        sciara->substates->Mb
    );

    cudaDeviceSynchronize();

    // Global reduction (sum) on Sh
    if (sciara->simulation->step % reduceInterval == 0) {
      total_current_lava = thrust::reduce(
        sciara->substates->Sh, 
        sciara->substates->Sh + sciara->domain->rows * sciara->domain->cols,
        0.0,
        thrust::plus<double>()
      );
    }

    //if (sciara->simulation->step % 1000 == 0) {
    //  printf("Step %d\n", sciara->simulation->step);
    //}
  }

  double cl_time = static_cast<double>(cl_timer.getTimeMilliseconds()) / 1000.0;
  printf(" %2d; %2d; %7.3f\n", block_size_d0, block_size_d1, cl_time);
  //printf("Elapsed time [s]: %lf\n", cl_time);
  //printf("Emitted lava [m]: %lf\n", sciara->simulation->total_emitted_lava);
  //printf("Current lava [m]: %lf\n", total_current_lava);
  //printf("Saving output to %s...\n", argv[OUTPUT_PATH_ID]);
  saveConfiguration(argv[OUTPUT_PATH_ID], sciara);

  //printf("Releasing memory...\n");
  finalize(sciara);

  cudaFree(host_device_emissions);

  return 0;
}
