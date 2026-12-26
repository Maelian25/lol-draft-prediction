export interface TrainingPoint {
  epoch: number
  train_loss: number | null
  val_loss: number | null
  train_top1: number | null
  train_top5: number | null
  train_top10: number | null
  val_top1: number | null
  val_top5: number | null
  val_top10: number | null
  val_role_acc: number | null
  val_wr_mae: number | null
  val_wr_mae_late: number | null
  val_wr_acc_late: number | null
  val_pick_top10: number | null
  val_ban_top10: number | null
}

export interface ModelRunOverview {
  run_name: string
  family: 'v3' | 'graphnet' | 'transformer' | 'mlp' | 'oracle' | 'other'
  epochs: number
  best_epoch: number | null
  best_val_top10: number | null
  best_val_top5: number | null
  best_val_top1: number | null
  best_val_loss: number | null
  best_val_role_acc: number | null
  best_val_wr_acc_late: number | null
  best_val_wr_mae_late: number | null
  curve: TrainingPoint[]
}

export interface ModelDetailOverview {
  id: number
  key: string
  name: string
  label: string
  weights_loaded: boolean
  weights_source: string
  checkpoint_file: string | null
  checkpoint_size_mb: number | null
  best_epoch: number | null
  best_val_metric: number | null
  trainable_params: number
  total_tensors_elements: number
  mtl_loss_log_vars: number[] | null
  architecture: Record<string, string | number | boolean>
  hyperparameters: Record<string, string | number | boolean>
  best_metrics: {
    val_loss: number | null
    val_top1: number | null
    val_top5: number | null
    val_top10: number | null
    val_role_acc: number | null
    val_wr_mae: number | null
    val_wr_mae_late: number | null
    val_wr_acc_late: number | null
  }
  active_run: string | null
}

export interface DatasetOverview {
  available: boolean
  matches_file: string | null
  total_matches: number
  regions: Record<string, number>
  patches: Record<string, number>
  blue_winrate: number | null
  red_winrate: number | null
  avg_duration_min: number | null
  missing_bans_count: number
  game_states_total: number
  train_states: number
  val_states: number
  num_champions: number
  synergy_matrix_ready: boolean
  counter_matrix_ready: boolean
  champion_embeddings_ready: boolean
}

export interface ModelsOverviewResponse {
  device: string
  generated_at: string
  models: ModelDetailOverview[]
  runs: ModelRunOverview[]
  dataset: DatasetOverview
}
