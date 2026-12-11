#include "Sciara.h"
#include "io.h"
#include "util.hpp"
#include <stdint.h>

// ----------------------------------------------------------------------------
// I/O parameters used to index argv[]
// ----------------------------------------------------------------------------
#define INPUT_PATH_ID          1
#define OUTPUT_PATH_ID         2
#define MAX_STEPS_ID           3
#define REDUCE_INTERVL_ID      4
#define THICKNESS_THRESHOLD_ID 5

// ----------------------------------------------------------------------------
// Read/Write access macros linearizing single/multy layer buffer 2D indices
// ----------------------------------------------------------------------------
#define SET(M, columns, i, j, value) ((M)[(((i) * (columns)) + (j))] = (value))
#define GET(M, columns, i, j) (M[(((i) * (columns)) + (j))])
#define BUF_SET(M, rows, columns, n, i, j, value) ( (M)[( ((n)*(rows)*(columns)) + ((i)*(columns)) + (j) )] = (value) )
#define BUF_GET(M, rows, columns, n, i, j) ( M[( ((n)*(rows)*(columns)) + ((i)*(columns)) + (j) )] )

// ----------------------------------------------------------------------------
// computing kernels, aka elementary processes in the XCA terminology
// ----------------------------------------------------------------------------
void emitLava(Sciara *sciara) {
  int i, j;
  double h = 0.0, h_vent = 0.0, emitted = 0.0;

  for (size_t k = 0; k < sciara->simulation->vent.size(); k++) {
    i = sciara->simulation->vent[k].y();
    j = sciara->simulation->vent[k].x();
    h = GET(sciara->substates->Sh, sciara->domain->cols, i, j);
    h_vent = sciara->simulation->vent[k].thickness(
        sciara->simulation->elapsed_time, 
        sciara->parameters->Pclock, 
        sciara->simulation->emission_time, 
        sciara->parameters->Pac);

    SET(sciara->substates->Sh, sciara->domain->cols, i, j, h + h_vent);
    SET(sciara->substates->ST, sciara->domain->cols, i, j, sciara->parameters->PTvent);
  }
}

void outflows(int i, int j, Sciara *sciara)
{
    if (GET(sciara->substates->Sh, sciara->domain->cols, i, j) <= 0)
        return;

    const int cols = sciara->domain->cols;
    const double h0 = GET(sciara->substates->Sh, cols, i, j);
    const double sz0 = GET(sciara->substates->Sz, cols, i, j);
    const double T = GET(sciara->substates->ST, cols, i, j);

    const double rr = pow(10.0, sciara->parameters->a + sciara->parameters->b * T);
    const double hc = pow(10.0, sciara->parameters->c + sciara->parameters->d * T);
    const double w = sciara->parameters->Pc;

    double H[MOORE_NEIGHBORS];
    uint8_t eliminated[MOORE_NEIGHBORS];

    H[0] = sz0;
    eliminated[0] = 0;

    const double central_level = sz0 + h0;

    for (int k = 1; k < MOORE_NEIGHBORS; k++)
    {
        int ni = i + sciara->X->Xi[k];
        int nj = j + sciara->X->Xj[k];

        double sz = GET(sciara->substates->Sz, cols, ni, nj);
        double hk = GET(sciara->substates->Sh, cols, ni, nj);

        double z = (k < VON_NEUMANN_NEIGHBORS)
            ? sz
            : sz0 - (sz0 - sz) / 1.4142135623730951;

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
    uint8_t loop;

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
        int ni = i + sciara->X->Xi[k];
        int nj = j + sciara->X->Xj[k];

        double sz = GET(sciara->substates->Sz, cols, ni, nj);
        double hk = GET(sciara->substates->Sh, cols, ni, nj);

        double z = (k < VON_NEUMANN_NEIGHBORS)
            ? sz
            : sz0 - (sz0 - sz) / 1.4142135623730951;

        double delta = central_level - (z + hk);

        double cos_theta = w / sqrt(w * w + delta * delta);

        double out = (!eliminated[k] && h0 > hc * cos_theta)
            ? rr * (avg - H[k])
            : 0.0;

        BUF_SET(sciara->substates->Sf, sciara->domain->rows, sciara->domain->cols, k - 1, i, j, out);
    }
}

void massBalance(int i, int j, Sciara *sciara) {
  const int inflowsIndices[NUMBER_OF_OUTFLOWS] = {3, 2, 1, 0, 6, 7, 4, 5};
  double T_in;
  double h_in;
  double h_out;
  double h = GET(sciara->substates->Sh, sciara->domain->cols, i, j);
  double T = GET(sciara->substates->ST, sciara->domain->cols, i, j);
  double h_next = h;
  double T_next = h * T;

  for (int n = 1; n < MOORE_NEIGHBORS; n++)
  {
    T_in = GET(sciara->substates->ST, sciara->domain->cols, i + sciara->X->Xi[n], j + sciara->X->Xj[n]);
    h_in = BUF_GET(sciara->substates->Sf, sciara->domain->rows, 
        sciara->domain->cols, inflowsIndices[n - 1], i + sciara->X->Xi[n], j + sciara->X->Xj[n]);

    h_out = BUF_GET(sciara->substates->Sf, sciara->domain->rows, sciara->domain->cols, n - 1, i, j);

    h_next += h_in - h_out;
    T_next += (h_in * T_in - h_out * T);
  }

  if (h_next > 0)
  {
    T_next /= h_next;
    SET(sciara->substates->ST_next, sciara->domain->cols, i, j, T_next);
    SET(sciara->substates->Sh_next, sciara->domain->cols, i, j, h_next);
  }
}

void temperatureDrop(int i, int j, Sciara *sciara) {
  double nT, aus;
  double z = GET(sciara->substates->Sz, sciara->domain->cols, i, j);
  double h = GET(sciara->substates->Sh, sciara->domain->cols, i, j);
  double T = GET(sciara->substates->ST, sciara->domain->cols, i, j);

  if (h > 0 && GET(sciara->substates->Mb, sciara->domain->cols, i, j) == 0)
  {
    aus = 1.0 + (3 * pow(T, 3.0) * sciara->parameters->Pepsilon * sciara->parameters->Psigma * sciara->parameters->Pclock * sciara->parameters->Pcool) / (sciara->parameters->Prho * sciara->parameters->Pcv * h * sciara->parameters->Pac);
    nT = T / pow(aus, 1.0 / 3.0);

    if (nT > sciara->parameters->PTsol) // no solidification
      SET(sciara->substates->ST, sciara->domain->cols, i, j, nT);
    else // solidification
    {
      SET(sciara->substates->Sz, sciara->domain->cols, i, j, z + h);
      SET(sciara->substates->Sh, sciara->domain->cols, i, j, 0.0);
      SET(sciara->substates->ST, sciara->domain->cols, i, j, sciara->parameters->PTsol);
      SET(sciara->substates->Mh_solid, sciara->domain->cols, i, j, GET(sciara->substates->Mh_solid, sciara->domain->cols, i, j) + h);
    }
  }
}

void boundaryConditions(int i, int j, Sciara *sciara) {
  if (GET(sciara->substates->Mb, sciara->domain->cols, i, j)) {
    SET(sciara->substates->Sh, sciara->domain->cols, i, j, 0.0);
    SET(sciara->substates->ST, sciara->domain->cols, i, j, 0.0);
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

  // Domain boundaries and neighborhood
  int i_start = 0, i_end = sciara->domain->rows; // [i_start,i_end[: kernels application range along the rows
  int j_start = 0, j_end = sciara->domain->cols; // [j_start,j_end[: kernels application range along the cols

  // avoid out-of-bounds neighbor accesses: run kernels on internal cells when possible
  if (sciara->domain->rows > 2 && sciara->domain->cols > 2) {
    i_start = 1;
    i_end = sciara->domain->rows - 1;
    j_start = 1;
    j_end = sciara->domain->cols - 1;
  }

  // simulation initialization and loop
  double total_current_lava = -1;
  simulationInitialize(sciara);

  util::Timer cl_timer;

  int reduceInterval = atoi(argv[REDUCE_INTERVL_ID]);
  double thickness_threshold = atof(argv[THICKNESS_THRESHOLD_ID]);
  while (
      (max_steps > 0 && sciara->simulation->step < max_steps) || 
      (sciara->simulation->elapsed_time <= sciara->simulation->effusion_duration) || 
      (total_current_lava == -1 || total_current_lava > thickness_threshold))
  {
    sciara->simulation->elapsed_time += sciara->parameters->Pclock;
    sciara->simulation->step++;

    // emitLava function (DO NOT PARALLELIZE IT) and update the Sh and ST state variables
    emitLava(sciara); // updates: Sh, ST

    // Apply the outflows kernel to the whole domain
#pragma omp parallel for
    for (int i = i_start; i < i_end; i++)
      for (int j = j_start; j < j_end; j++)
        outflows(i, j, sciara);

    // Apply the massBalance mass balance kernel to the whole domain and update the Sh and ST state variables
#pragma omp parallel for
    for (int i = i_start; i < i_end; i++)
      for (int j = j_start; j < j_end; j++)
        massBalance(i, j, sciara);
    swap(sciara->substates->Sh, sciara->substates->Sh_next);
    swap(sciara->substates->ST, sciara->substates->ST_next);

    // Apply the temperatureDrop kernel to the whole domain
#pragma omp parallel for
    for (int i = i_start; i < i_end; i++)
      for (int j = j_start; j < j_end; j++)
        temperatureDrop(i, j, sciara);

    // Apply the boundaryConditions kernel to the whole domain and update the Sh and ST state variables
#pragma omp parallel for
    for (int i = i_start; i < i_end; i++)
      for (int j = j_start; j < j_end; j++)
        boundaryConditions(i, j, sciara);

    if (sciara->simulation->step % reduceInterval == 0) {
      total_current_lava = 0.0;
#pragma omp parallel for reduction(+:total_current_lava)
      for (int c = 0; c < sciara->domain->rows*sciara->domain->cols; c++)
        total_current_lava += sciara->substates->Sh[c];
    }
  }

  double cl_time = static_cast<double>(cl_timer.getTimeMilliseconds()) / 1000.0;
  printf("Step %d\n", sciara->simulation->step);
  printf("Elapsed time [s]: %lf\n", cl_time);
  printf("Emitted lava [m]: %lf\n", sciara->simulation->total_emitted_lava);
  printf("Current lava [m]: %lf\n", total_current_lava);

  printf("Saving output to %s...\n", argv[OUTPUT_PATH_ID]);
  saveConfiguration(argv[OUTPUT_PATH_ID], sciara);

  printf("Releasing memory...\n");
  finalize(sciara);

  return 0;
}
