/* xw_interp_mb.h -- the plan interpreter API for xw_interp.c.
 * ModelBlaster with the plan-interpreter layout (interp/core/mb_interp.h): included as is. ModelBlaster trees from before
 * the rename (the pin e108f141, vsros-a9-k3*, k3-kern-m5; built with -DXW_INTERP_OLD_MB by the Makefile): their header
 * and the old names, mapped to the mbpi_ names this adapter uses. */
#ifndef XW_INTERP_MB_H
#define XW_INTERP_MB_H
#ifdef XW_INTERP_OLD_MB
#include "k3ir.h"
#define mbpi_argval k3x_argval
#define mbpi_backend k3_backend
#define mbpi_cur_team k3_cur_team
#define mbpi_esz k3_esz
#define mbpi_graph k3_graph
#define mbpi_host_ns k3_host_ns
#define mbpi_kind_names k3_kind_names
#define mbpi_load_graph k3x_load_graph
#define mbpi_mm_main k3mm_main
#define mbpi_now_ns k3_now_ns
#define mbpi_op k3_op
#define mbpi_parallel k3_parallel
#define mbpi_parse_cpus k3x_parse_cpus
#define mbpi_periodic_hook k3x_periodic_hook
#define mbpi_pool k3_pool
#define mbpi_pool2_mode k3_pool2_mode
#define mbpi_pool2_start k3_pool2_start
#define mbpi_pool_block k3_pool_block
#define mbpi_pool_is_static k3_pool_is_static
#define mbpi_pool_mode k3_pool_mode
#define mbpi_pool_size k3_pool_size
#define mbpi_pool_start k3_pool_start
#define mbpi_pool_stop k3_pool_stop
#define mbpi_prep k3_prep
#define mbpi_prepare k3x_prepare
#define mbpi_ptr k3_ptr
#define mbpi_range_fn k3_range_fn
#define mbpi_read_file k3x_read_file
#define mbpi_ref_run k3_ref_run
#define mbpi_remote k3_remote
#define mbpi_rowinv k3_rowinv
#define mbpi_rowinv_apply k3_rowinv_apply
#define mbpi_rowinv_counts k3_rowinv_counts
#define mbpi_rowinv_plan k3_rowinv_plan
#define mbpi_run_op_timed k3x_run_op_timed
#define mbpi_run_ops k3x_run_ops
#define mbpi_setup_flags k3x_setup_flags
#define mbpi_team_parallel k3mm_team_parallel
#define mbpi_team_size k3mm_team_size
#define mbpi_team_static k3mm_team_static
#define mbpi_tensor k3_tensor
#else
#include "mb_interp.h"
#endif
#endif
